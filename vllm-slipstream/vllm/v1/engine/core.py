# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import gc
import os
import queue
import signal
import threading
import time
from collections import deque
from collections.abc import Generator
from concurrent.futures import Future
from contextlib import ExitStack, contextmanager
from inspect import isclass, signature
from logging import DEBUG
from typing import Any, Callable, Optional, TypeVar, Union

import msgspec
import zmq

from vllm.config import ParallelConfig, VllmConfig
from vllm.distributed import stateless_destroy_torch_distributed_process_group
from vllm.logger import init_logger
from vllm.logging_utils.dump_input import dump_engine_exception
from vllm.lora.request import LoRARequest
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.multimodal.cache import engine_receiver_cache_from_config
from vllm.tasks import POOLING_TASKS, SupportedTask
from vllm.transformers_utils.config import (
    maybe_register_config_serialize_by_value)
from vllm.utils import (decorate_logs, get_hash_fn_by_name, make_zmq_socket,
                        resolve_obj_by_qualname, set_process_title)
from vllm.v1.core.kv_cache_utils import (BlockHash,
                                         generate_scheduler_kv_cache_config,
                                         get_kv_cache_configs,
                                         get_request_block_hasher,
                                         init_none_hash)
from vllm.v1.core.sched.interface import SchedulerInterface
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.core.sched.scheduler import Scheduler as V1Scheduler
from vllm.v1.engine import (EngineCoreOutputs, EngineCoreRequest,
                            EngineCoreRequestType,
                            ReconfigureDistributedRequest, ReconfigureRankType,
                            UtilityOutput, UtilityResult)
from vllm.v1.engine.utils import (EngineHandshakeMetadata, EngineZmqAddresses,
                                  get_device_indices)
from vllm.v1.executor.abstract import Executor
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.metrics.stats import SchedulerStats
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.request import Request, RequestStatus
from vllm.v1.serial_utils import MsgpackDecoder, MsgpackEncoder
from vllm.v1.structured_output import StructuredOutputManager
from vllm.version import __version__ as VLLM_VERSION

logger = init_logger(__name__)

POLLING_TIMEOUT_S = 2.5
HANDSHAKE_TIMEOUT_MINS = 5

_R = TypeVar('_R')  # Return type for collective_rpc


class EngineCore:
    """Inner loop of vLLM's Engine."""

    def __init__(self,
                 vllm_config: VllmConfig,
                 executor_class: type[Executor],
                 log_stats: bool,
                 executor_fail_callback: Optional[Callable] = None):

        # plugins need to be loaded at the engine/scheduler level too
        from vllm.plugins import load_general_plugins
        load_general_plugins()

        self.vllm_config = vllm_config
        logger.info("Initializing a V1 LLM engine (v%s) with config: %s",
                    VLLM_VERSION, vllm_config)

        self.log_stats = log_stats

        # Setup Model.
        self.model_executor = executor_class(vllm_config)
        if executor_fail_callback is not None:
            self.model_executor.register_failure_callback(
                executor_fail_callback)

        self.available_gpu_memory_for_kv_cache = -1

        # Setup KV Caches and update CacheConfig after profiling.
        num_gpu_blocks, num_cpu_blocks, kv_cache_config = \
            self._initialize_kv_caches(vllm_config)

        vllm_config.cache_config.num_gpu_blocks = num_gpu_blocks
        vllm_config.cache_config.num_cpu_blocks = num_cpu_blocks
        self.collective_rpc("initialize_cache",
                            args=(num_gpu_blocks, num_cpu_blocks))

        self.structured_output_manager = StructuredOutputManager(vllm_config)

        # Setup scheduler.
        if isinstance(vllm_config.scheduler_config.scheduler_cls, str):
            Scheduler = resolve_obj_by_qualname(
                vllm_config.scheduler_config.scheduler_cls)
        else:
            Scheduler = vllm_config.scheduler_config.scheduler_cls

        # This warning can be removed once the V1 Scheduler interface is
        # finalized and we can maintain support for scheduler classes that
        # implement it
        if Scheduler is not V1Scheduler:
            logger.warning(
                "Using configured V1 scheduler class %s. "
                "This scheduler interface is not public and "
                "compatibility may not be maintained.",
                vllm_config.scheduler_config.scheduler_cls)

        if len(kv_cache_config.kv_cache_groups) == 0:
            # Encoder models without KV cache don't support
            # chunked prefill. But do SSM models?
            logger.info("Disabling chunked prefill for model without KVCache")
            vllm_config.scheduler_config.chunked_prefill_enabled = False

        self.scheduler: SchedulerInterface = Scheduler(
            vllm_config=vllm_config,
            kv_cache_config=kv_cache_config,
            structured_output_manager=self.structured_output_manager,
            include_finished_set=vllm_config.parallel_config.data_parallel_size
            > 1,
            log_stats=self.log_stats,
        )
        self.use_spec_decode = vllm_config.speculative_config is not None
        if self.scheduler.connector is not None:  # type: ignore
            self.model_executor.init_kv_output_aggregator(
                self.scheduler.connector.get_finished_count())  # type: ignore

        self.mm_registry = mm_registry = MULTIMODAL_REGISTRY
        self.mm_receiver_cache = engine_receiver_cache_from_config(
            vllm_config, mm_registry)

        # Setup batch queue for pipeline parallelism.
        # Batch queue for scheduled batches. This enables us to asynchronously
        # schedule and execute batches, and is required by pipeline parallelism
        # to eliminate pipeline bubbles.
        self.batch_queue_size = self.model_executor.max_concurrent_batches
        self.batch_queue: Optional[deque[tuple[Future[ModelRunnerOutput],
                                               SchedulerOutput]]] = None
        if self.batch_queue_size > 1:
            logger.info("Batch queue is enabled with size %d",
                        self.batch_queue_size)
            self.batch_queue = deque(maxlen=self.batch_queue_size)

        self.request_block_hasher: Optional[Callable[[Request],
                                                     list[BlockHash]]] = None
        if (self.vllm_config.cache_config.enable_prefix_caching
                or self.scheduler.get_kv_connector() is not None):

            block_size = vllm_config.cache_config.block_size
            caching_hash_fn = get_hash_fn_by_name(
                vllm_config.cache_config.prefix_caching_hash_algo)
            init_none_hash(caching_hash_fn)

            self.request_block_hasher = get_request_block_hasher(
                block_size, caching_hash_fn)

        self.step_fn = (self.step if self.batch_queue is None else
                        self.step_with_batch_queue)

        # Dynamic KV injection: load KV index if env var is set.
        # Only active inside the EngineCore subprocess where torch is available.
        self._kv_index: Optional[dict] = None
        kv_index_path = os.environ.get("VLLM_KV_STORE_INDEX")
        if kv_index_path:
            import json as _json
            with open(kv_index_path) as _f:
                raw = _json.load(_f)
            # Resolve relative paths relative to the index file's directory
            import pathlib as _pathlib
            _base = _pathlib.Path(kv_index_path).parent
            for entry in raw.values():
                p = _pathlib.Path(entry["path"])
                if not p.is_absolute():
                    entry["path"] = str(_base / p)
            self._kv_index = raw
            logger.info("[KV inject] Loaded KV index with %d docs from %s",
                        len(raw), kv_index_path)

        # Mid-decode KV injections queued from INJECT_KV messages.
        # Consumed (and cleared) in step() before forwarding SchedulerOutput.
        self._pending_mid_injections: dict[str, Any] = {}

        # Level 4: pending GPU→GPU block remaps after online D' prefill.
        # Each entry: (main_req_id, src_block_ids).
        self._pending_block_remaps: list[tuple[str, list[int]]] = []

        # Level 4: mapping from d_prime_req_id → (main_req_id, pad_blocks).
        # Populated in preprocess_add_request when "_kv_target_req_id" is set.
        # Consumed (auto-remap queued) in step() when D' finishes.
        self._d_prime_auto_remap: dict[str, tuple[str, int]] = {}

        # Shadow-attend-D: before shadow D' prefill runs, copy main's first
        # pad_blocks blocks' KV (containing Q_prefix + D) into shadow's first
        # pad_blocks blocks so D' prefill attends to real D (not garbage).
        # Populated here; consumed once in gpu_model_runner's new-req loop.
        self._d_attend_pending: dict[str, tuple[str, int]] = {}

        # Q re-prefill: mapping from q_reprefill_req_id → dict with keys:
        #   main_req_id, q_start_tok, main_q_start_pos, q_len
        # Populated in add_request when "_kv_q_reprefill_main_req_id" is set.
        # Consumed when Q_reprefill finishes (slot copy queued).
        self._q_reprefill_map: dict[str, dict] = {}
        # Pending token-level KV slot copies: list of (src_slots, dst_slots).
        # Consumed in step() by attaching to scheduler_output.
        self._pending_q_reprefill_slot_copies: list[tuple[list[int], list[int]]] = []

        # [★ADOPTED — the paper "ours" config sets this to 1
        #  (experiments/configs/methods.yaml), as do all other methods.
        #  It is a SAFETY mechanism, not a speedup: because each request is
        #  tagged with a cache_salt derived from its own (D-set, query), every
        #  cross-request lookup misses, so prefix caching yields no hits either
        #  way. What this flag buys is that the prefix-cache bookkeeping, which
        #  runs regardless, stays consistent with mid-decode KV injection.]
        # Injection-aware APC: when ON, deregister main's PAD slots from the
        # prefix-cache registry after D' KV is remapped into them. This
        # prevents future requests from falsely hitting the stale [pad]*N-based
        # hash entries (which point to blocks now containing D' KV instead of
        # pad-text KV). Text-only prefix caching for the [sys][D] portion is
        # unaffected and behaves identically to vanilla vLLM prefix caching.
        # Default OFF = bit-identical to upstream behavior.
        self._injection_aware_apc = bool(int(
            os.environ.get("SKIPPAD_INJECTION_AWARE_APC", "0")))

        # Track main_req_ids that have received at least one D' inject. We
        # repeatedly uncache their PAD slots every step until the main request
        # finishes. Why every step (not just once at remap):
        #   - _maybe_auto_remap fires BEFORE update_from_output (which is where
        #     cache_full_blocks runs). If a uncache hits block_hash=None, the
        #     subsequent cache_full_blocks in the SAME step re-caches the block
        #     with stale hash, leaving a stale entry. Running uncache repeatedly
        #     across steps eventually catches the post-cache window.
        #   - Idempotent: blocks already uncached are no-op.
        # Populated in _maybe_auto_remap, drained in step() after
        # update_from_output, cleared in abort_requests / on request finish.
        self._inject_aware_pending: dict[str, int] = {}

    def _initialize_kv_caches(
            self, vllm_config: VllmConfig) -> tuple[int, int, KVCacheConfig]:
        start = time.time()

        # Get all kv cache needed by the model
        kv_cache_specs = self.model_executor.get_kv_cache_specs()

        has_kv_cache = any(kv_cache_spec for kv_cache_spec in kv_cache_specs)
        if has_kv_cache:
            if os.environ.get("VLLM_ELASTIC_EP_SCALE_UP_LAUNCH") == "1":
                dp_group = getattr(self, "dp_group", None)
                assert dp_group is not None
                self.available_gpu_memory_for_kv_cache = \
                    ParallelConfig.sync_kv_cache_memory_size(dp_group, -1)
                available_gpu_memory = [
                    self.available_gpu_memory_for_kv_cache
                ] * len(kv_cache_specs)
            else:
                # Profiles the peak memory usage of the model to determine how
                # much memory can be allocated for kv cache.
                available_gpu_memory = (
                    self.model_executor.determine_available_memory())
                self.available_gpu_memory_for_kv_cache = \
                    available_gpu_memory[0]
        else:
            # Attention free models don't need memory for kv cache
            available_gpu_memory = [0] * len(kv_cache_specs)

        assert len(kv_cache_specs) == len(available_gpu_memory)

        kv_cache_configs = get_kv_cache_configs(vllm_config, kv_cache_specs,
                                                available_gpu_memory)
        scheduler_kv_cache_config = generate_scheduler_kv_cache_config(
            kv_cache_configs)
        num_gpu_blocks = scheduler_kv_cache_config.num_blocks
        num_cpu_blocks = 0

        # Initialize kv cache and warmup the execution
        self.model_executor.initialize_from_config(kv_cache_configs)

        elapsed = time.time() - start
        logger.info(("init engine (profile, create kv cache, "
                     "warmup model) took %.2f seconds"), elapsed)
        return num_gpu_blocks, num_cpu_blocks, scheduler_kv_cache_config

    def get_supported_tasks(self) -> tuple[SupportedTask, ...]:
        return self.model_executor.supported_tasks

    def add_request(self, request: Request, request_wave: int = 0):
        """Add request to the scheduler.

        `request_wave`: indicate which wave of requests this is expected to
        belong to in DP case
        """
        # Validate the request_id type.
        if not isinstance(request.request_id, str):
            raise TypeError(
                f"request_id must be a string, got {type(request.request_id)}")

        if pooling_params := request.pooling_params:
            supported_pooling_tasks = [
                task for task in self.get_supported_tasks()
                if task in POOLING_TASKS
            ]

            if pooling_params.task not in supported_pooling_tasks:
                raise ValueError(f"Unsupported task: {pooling_params.task!r} "
                                 f"Supported tasks: {supported_pooling_tasks}")

        if request.kv_transfer_params is not None and (
                not self.scheduler.get_kv_connector()):
            logger.warning("Got kv_transfer_params, but no KVConnector found. "
                           "Disabling KVTransfer for this request.")

        # Level 4: register D' auto-remap AFTER the request is in the
        # scheduler (same thread as _maybe_auto_remap — no race).
        extra = (request.sampling_params.extra_args
                 if request.sampling_params else None)
        if extra and "_kv_target_req_id" in extra:
            main_req_id = str(extra["_kv_target_req_id"])
            pad_blocks = int(extra.get("_d_prime_pad_blocks", 0))
            self._d_prime_auto_remap[request.request_id] = (
                main_req_id, pad_blocks)
            # [★ADOPTED — "Method A" = shadow-attend-D (a.k.a. D'-attend-D), value 1;
            #  ⊘ABLATION: wo_attn (Exp 10, "w/o integ" — ablating mid-decode context integration)
            #  sets SKIPPAD_SHADOW_ATTEND_D=0 to turn it off.]
            # Shadow-attend-D: also register for one-shot KV copy from main's
            # first pad_blocks blocks (containing D's KV) into shadow's first
            # pad_blocks blocks before D' prefill runs. Consumed once in
            # gpu_model_runner's new-request loop. Enable via env var.
            if bool(int(os.environ.get("SKIPPAD_SHADOW_ATTEND_D", "0"))):
                self._d_attend_pending[request.request_id] = (
                    main_req_id, pad_blocks)
            logger.info(
                "[KV remap] D' auto-remap registered: %s → main %s "
                "(pad_blocks=%d)",
                request.request_id, main_req_id, pad_blocks)

        # Injection-aware APC: a SkipPAD MAIN request reserves PAD slots that
        # will receive D' KV later. Register it here (at add_request time) so
        # we uncache its PAD slots every step regardless of whether any D'
        # shadow eventually fires. Without this early registration, a main
        # that completes before its docs_chunk_gen yields any chunks (warmup,
        # short-decode, cancelled-on-max-tokens) leaves stale [pad]*N cache
        # entries that contaminate future cross-request lookups.
        if (self._injection_aware_apc and extra
                and "_kv_d_prime_num_blocks" in extra
                and int(extra.get("_kv_d_prime_num_blocks", 0)) > 0):
            main_pad_blocks = int(extra.get("_kv_d_prime_start_block", 0))
            self._inject_aware_pending[request.request_id] = main_pad_blocks

        if extra and "_kv_q_reprefill_main_req_id" in extra:
            self._q_reprefill_map[request.request_id] = {
                "main_req_id":        str(extra["_kv_q_reprefill_main_req_id"]),
                "q_start_tok":        int(extra.get("_kv_q_reprefill_q_start_tok", 0)),
                "main_q_start_pos":   int(extra.get("_kv_q_reprefill_main_q_start_pos", 0)),
                "q_len":              int(extra.get("_kv_q_reprefill_q_len", 0)),
            }
            logger.info(
                "[Q re-prefill] Registered: %s → main %s "
                "(q_start_tok=%d, main_q_start_pos=%d, q_len=%d)",
                request.request_id,
                extra["_kv_q_reprefill_main_req_id"],
                extra.get("_kv_q_reprefill_q_start_tok", 0),
                extra.get("_kv_q_reprefill_main_q_start_pos", 0),
                extra.get("_kv_q_reprefill_q_len", 0))

        self.scheduler.add_request(request)

    def abort_requests(self, request_ids: list[str]):
        """Abort requests from the scheduler."""

        # TODO: The scheduler doesn't really need to know the
        # specific finish reason, TBD whether we propagate that
        # (i.e. client-aborted vs stop criteria met).
        self.scheduler.finish_requests(request_ids,
                                       RequestStatus.FINISHED_ABORTED)

    def execute_model_with_error_logging(
        self,
        model_fn: Callable[[SchedulerOutput], ModelRunnerOutput],
        scheduler_output: SchedulerOutput,
    ) -> ModelRunnerOutput:
        """Execute the model and log detailed info on failure."""
        try:
            return model_fn(scheduler_output)
        except Exception as err:
            # We do not want to catch BaseException here since we're only
            # interested in dumping info when the exception is due to an
            # error from execute_model itself.

            # NOTE: This method is exception-free
            dump_engine_exception(self.vllm_config, scheduler_output,
                                  self.scheduler.make_stats())
            raise err

    def step(self) -> tuple[dict[int, EngineCoreOutputs], bool]:
        """Schedule, execute, and make output.

        Returns tuple of outputs and a flag indicating whether the model
        was executed.
        """

        # Check for any requests remaining in the scheduler - unfinished,
        # or finished and not yet removed from the batch.
        if not self.scheduler.has_requests():
            return {}, False
        scheduler_output = self.scheduler.schedule()
        # Attach any pending mid-decode KV injections so the worker can write
        # them before the next forward pass.
        if self._pending_mid_injections:
            scheduler_output.mid_decode_kv_injections = \
                self._pending_mid_injections
            self._pending_mid_injections = {}
        if self._pending_block_remaps:
            scheduler_output.pending_block_remaps = self._pending_block_remaps
            self._pending_block_remaps = []
        if self._pending_q_reprefill_slot_copies:
            scheduler_output.pending_q_reprefill_slot_copies = \
                self._pending_q_reprefill_slot_copies
            self._pending_q_reprefill_slot_copies = []
        # Shadow-attend-D: attach pending D-copy entries so gpu_model_runner
        # copies main's D blocks into shadow's prefix blocks BEFORE the
        # shadow's D' prefill forward pass runs.
        if self._d_attend_pending:
            # Build (shadow_req_id, main_req_id, pad_blocks) list for entries
            # whose shadow request is newly scheduled this step. Others stay
            # pending until their schedule step.
            scheduled_new = {r.req_id for r in scheduler_output.scheduled_new_reqs}
            to_dispatch = []
            for sid in list(self._d_attend_pending.keys()):
                if sid in scheduled_new:
                    main_id, pb = self._d_attend_pending.pop(sid)
                    to_dispatch.append((sid, main_id, pb))
            if to_dispatch:
                scheduler_output.pending_d_attend_copies = to_dispatch
        model_output = self.execute_model_with_error_logging(
            self.model_executor.execute_model,  # type: ignore
            scheduler_output)
        # Level 4: detect D' prefill jobs finishing this step and queue their
        # block remaps *before* update_from_output() frees D' blocks.
        if self._d_prime_auto_remap and model_output is not None:
            self._maybe_auto_remap(model_output)
        # Q re-prefill: detect finished Q_reprefill jobs, queue slot copies.
        if self._q_reprefill_map and model_output is not None:
            self._maybe_finalize_q_reprefill(model_output)
        engine_core_outputs = self.scheduler.update_from_output(
            scheduler_output, model_output)  # type: ignore

        # Injection-aware APC: drain pending uncache requests AFTER
        # update_from_output (which is where cache_full_blocks runs). One
        # in-step call from _maybe_auto_remap is not enough — cache_full_blocks
        # may re-cache blocks that had block_hash=None at remap time. Re-run
        # uncache here for any tracked main req. Drop entries whose request
        # is gone (request finished + freed).
        if self._injection_aware_apc and self._inject_aware_pending:
            for mid in list(self._inject_aware_pending.keys()):
                if mid not in self.scheduler.requests:
                    self._inject_aware_pending.pop(mid, None)
                    continue
                self._uncache_inject_blocks(
                    mid, self._inject_aware_pending[mid])

        return (engine_core_outputs,
                scheduler_output.total_num_scheduled_tokens > 0)

    def post_step(self, model_executed: bool) -> None:
        if self.use_spec_decode and model_executed:
            # Take the draft token ids.
            draft_token_ids = self.model_executor.take_draft_token_ids()
            if draft_token_ids is not None:
                self.scheduler.update_draft_token_ids(draft_token_ids)

    def step_with_batch_queue(
            self) -> tuple[Optional[dict[int, EngineCoreOutputs]], bool]:
        """Schedule and execute batches with the batch queue.
        Note that if nothing to output in this step, None is returned.

        The execution flow is as follows:
        1. Try to schedule a new batch if the batch queue is not full.
        If a new batch is scheduled, directly return an empty engine core
        output. In other words, fulfilling the batch queue has a higher priority
        than getting model outputs.
        2. If there is no new scheduled batch, meaning that the batch queue
        is full or no other requests can be scheduled, we block until the first
        batch in the job queue is finished.
        3. Update the scheduler from the output.
        """
        batch_queue = self.batch_queue
        assert batch_queue is not None

        # Try to schedule a new batch if the batch queue is not full, but
        # the scheduler may return an empty batch if all requests are scheduled.
        # Note that this is not blocking.
        assert len(batch_queue) < self.batch_queue_size

        model_executed = False
        if self.scheduler.has_requests():
            scheduler_output = self.scheduler.schedule()
            future = self.model_executor.execute_model(scheduler_output,
                                                       non_block=True)
            batch_queue.appendleft(
                (future, scheduler_output))  # type: ignore[arg-type]

            model_executed = scheduler_output.total_num_scheduled_tokens > 0
            if model_executed and len(batch_queue) < self.batch_queue_size \
                and not batch_queue[-1][0].done():
                # Don't block on next worker response unless the queue is full
                # or there are no more requests to schedule.
                return None, True

        elif not batch_queue:
            # Queue is empty. We should not reach here since this method should
            # only be called when the scheduler contains requests or the queue
            # is non-empty.
            return None, False

        # Block until the next result is available.
        future, scheduler_output = batch_queue.pop()
        model_output = self.execute_model_with_error_logging(
            lambda _: future.result(), scheduler_output)

        engine_core_outputs = self.scheduler.update_from_output(
            scheduler_output, model_output)

        return engine_core_outputs, model_executed

    def shutdown(self):
        self.structured_output_manager.clear_backend()
        if self.model_executor:
            self.model_executor.shutdown()
        if self.scheduler:
            self.scheduler.shutdown()

    def profile(self, is_start: bool = True):
        self.model_executor.profile(is_start)

    def reset_mm_cache(self):
        # NOTE: Since this is mainly for debugging, we don't attempt to
        # re-sync the internal caches (P0 processor, P0 mirror, P1 mirror)
        if self.scheduler.has_unfinished_requests():
            logger.warning("Resetting the multi-modal cache when requests are "
                           "in progress may lead to desynced internal caches.")

        if self.mm_receiver_cache is not None:
            self.mm_receiver_cache.clear_cache()

    def reset_prefix_cache(self):
        self.scheduler.reset_prefix_cache()

    def sleep(self, level: int = 1):
        self.model_executor.sleep(level)

    def wake_up(self, tags: Optional[list[str]] = None):
        self.model_executor.wake_up(tags)

    def is_sleeping(self) -> bool:
        return self.model_executor.is_sleeping

    def execute_dummy_batch(self):
        self.model_executor.execute_dummy_batch()

    def add_lora(self, lora_request: LoRARequest) -> bool:
        return self.model_executor.add_lora(lora_request)

    def remove_lora(self, lora_id: int) -> bool:
        return self.model_executor.remove_lora(lora_id)

    def list_loras(self) -> set[int]:
        return self.model_executor.list_loras()

    def pin_lora(self, lora_id: int) -> bool:
        return self.model_executor.pin_lora(lora_id)

    def save_sharded_state(
        self,
        path: str,
        pattern: Optional[str] = None,
        max_size: Optional[int] = None,
    ) -> None:
        self.model_executor.save_sharded_state(path=path,
                                               pattern=pattern,
                                               max_size=max_size)

    def collective_rpc(self,
                       method: Union[str, Callable[..., _R]],
                       timeout: Optional[float] = None,
                       args: tuple = (),
                       kwargs: Optional[dict[str, Any]] = None) -> list[_R]:
        return self.model_executor.collective_rpc(method, timeout, args,
                                                  kwargs)

    def save_tensorized_model(
        self,
        tensorizer_config,
    ) -> None:
        self.model_executor.save_tensorized_model(
            tensorizer_config=tensorizer_config, )

    def _load_external_kv(
            self, doc_ids: list[str]) -> "Optional[Any]":
        """Load precomputed KV tensors for the given doc IDs from disk.

        Returns an ExternalKVBlocks instance or None if no KV found.
        target_block_ids is left as a placeholder list; the gpu_model_runner
        patches it with the actual scheduler-allocated block IDs before writing.
        """
        if self._kv_index is None:
            return None

        import math
        import torch
        from vllm.v1.kv_injection import build_external_kv_blocks

        per_doc: list[Optional[torch.Tensor]] = []
        reference: Optional[torch.Tensor] = None
        for doc_id in doc_ids:
            entry = self._kv_index.get(doc_id)
            if entry is None:
                per_doc.append(None)
                continue
            raw = torch.load(entry["path"], map_location="cpu",
                             weights_only=False)
            # .pt files are dicts {"kv_blocks": Tensor, "num_tokens": int, ...}
            kv = raw["kv_blocks"] if isinstance(raw, dict) else raw
            per_doc.append(kv)
            if reference is None:
                reference = kv

        if reference is None:
            return None

        num_layers    = reference.shape[0]
        block_size    = reference.shape[3]
        num_kv_heads  = reference.shape[4]
        head_size     = reference.shape[5]

        combined: list[torch.Tensor] = []
        num_real_tokens = 0
        for kv, doc_id in zip(per_doc, doc_ids):
            entry = self._kv_index.get(doc_id)
            n_toks = entry["num_tokens"] if entry else 0
            n_blks = math.ceil(n_toks / block_size) if n_toks else 0
            if kv is not None:
                combined.append(kv)
                num_real_tokens += n_toks
            elif n_blks > 0:
                combined.append(torch.zeros(
                    num_layers, 2, n_blks, block_size, num_kv_heads, head_size,
                    dtype=reference.dtype))

        if not combined:
            return None

        kv_blocks = torch.cat(combined, dim=2)  # [L, 2, B_total, bs, H, d]
        total_blocks = kv_blocks.shape[2]
        # Use block-aligned token count so that the scheduler allocates exactly
        # total_blocks slots (ceil(num_tokens/bs) == total_blocks).
        # The prompt must also have total_blocks*block_size PAD tokens.
        num_tokens_aligned = total_blocks * block_size

        return build_external_kv_blocks(
            kv_blocks_tensor=kv_blocks,
            target_block_ids=list(range(total_blocks)),  # placeholder; patched in _update_states
            num_tokens=num_tokens_aligned,
        )

    def _maybe_auto_remap(self, model_output) -> None:
        """Queue GPU→GPU block remap for D' prefill jobs finishing this step.

        Called between execute_model() and update_from_output() so D' blocks
        are still allocated (GPU data valid) but not yet freed.  The queued
        remap is processed in the *next* execute_model() call; by then the
        allocator may have recycled the block IDs, but the GPU memory at those
        addresses is only overwritten during the forward pass — which happens
        after _update_states() runs the copy — so the data is safe.
        """
        req_id_to_index = getattr(model_output, 'req_id_to_index', None)
        sampled = getattr(model_output, 'sampled_token_ids', None)
        if not req_id_to_index:
            return
        for d_prime_id, (main_req_id, pad_blocks) in list(
                self._d_prime_auto_remap.items()):
            req = self.scheduler.requests.get(d_prime_id)
            if req is None:
                self._d_prime_auto_remap.pop(d_prime_id)
                continue
            idx = req_id_to_index.get(d_prime_id)
            if idx is None:
                continue  # D' not scheduled this step
            new_tokens = sampled[idx] if sampled else []
            max_tok = (req.sampling_params.max_tokens
                       if req.sampling_params else None)
            projected = req.num_output_tokens + len(new_tokens)
            if max_tok is not None and projected < max_tok:
                continue  # D' still generating
            # D' finishes this step: capture src_block_ids before blocks freed.
            all_block_ids = self.scheduler.kv_cache_manager.get_block_ids(
                d_prime_id)
            src_block_ids = list(all_block_ids[0])[pad_blocks:]
            self._pending_block_remaps.append((main_req_id, src_block_ids))
            if self._injection_aware_apc:
                # Register for repeated post-update_from_output uncache. One
                # call here is insufficient because cache_full_blocks runs in
                # update_from_output AFTER this hook, re-caching any blocks
                # whose hash was None when we tried to uncache.
                self._inject_aware_pending[main_req_id] = pad_blocks
                self._uncache_inject_blocks(main_req_id, pad_blocks)
            self._d_prime_auto_remap.pop(d_prime_id)
            logger.info(
                "[KV remap] Auto-remap: D' %s → main %s (%d blocks, "
                "%d pad blocks skipped)",
                d_prime_id, main_req_id, len(src_block_ids), pad_blocks)

    def _uncache_inject_blocks(self, main_req_id: str,
                               pad_blocks: int) -> None:
        """Injection-aware APC: deregister main's PAD slots from prefix cache.

        PAD slots are cached during main's prefill with hash
        sha256(parent, [pad]*N, salt) — but our remap then overwrites their
        KV with D' content. The stored hash thus claims "this block contains
        [pad]*N text" while the actual KV is D'_<docs>. Future requests with
        the same [pad]*N prefix would falsely hit these stale entries and
        reuse the wrong KV.

        Fix: after each remap, pop the inject blocks' entries from the
        cached_block_hash_to_block registry and clear their block_hash. The
        blocks remain physically allocated and serve THIS request correctly;
        they just become invisible to future prefix-cache lookups. Text-only
        [sys][D] prefix caching is unaffected.

        Idempotent: re-entering on already-uncached blocks is a no-op.
        Only called when SKIPPAD_INJECTION_AWARE_APC=1.

        Args:
            main_req_id: The main request receiving D' KV.
            pad_blocks: Number of ctx blocks BEFORE the PAD region in main's
                block layout. PAD slots span [pad_blocks .. pad_blocks +
                max_d_prime).
        """
        try:
            blocks = self.scheduler.kv_cache_manager.get_blocks(main_req_id)
        except Exception:
            return
        if not blocks.blocks:
            return
        # Determine PAD region end. max_d_prime is stored in main's
        # SamplingParams.extra_args["_kv_d_prime_num_blocks"].
        max_d_prime = 0
        main_req = self.scheduler.requests.get(main_req_id)
        if main_req is not None and main_req.sampling_params is not None:
            extra = getattr(main_req.sampling_params, "extra_args", None) or {}
            max_d_prime = int(extra.get("_kv_d_prime_num_blocks", 0))
        if max_d_prime <= 0:
            return
        block_pool = self.scheduler.kv_cache_manager.block_pool
        n_had_hash = 0
        n_evicted = 0
        n_none = 0
        for group_blocks in blocks.blocks:
            end = min(pad_blocks + max_d_prime, len(group_blocks))
            for blk in group_blocks[pad_blocks:end]:
                if blk.block_hash is None:
                    n_none += 1
                else:
                    n_had_hash += 1
                    if block_pool._maybe_evict_cached_block(blk):
                        n_evicted += 1
        if os.environ.get("SKIPPAD_DEBUG_APC", "0") == "1":
            logger.info(
                "[APC] uncache main=%s pad_range=[%d:%d) total=%d evicted=%d "
                "had_hash=%d none=%d",
                main_req_id, pad_blocks, pad_blocks + max_d_prime,
                max_d_prime, n_evicted, n_had_hash, n_none)

    def _maybe_finalize_q_reprefill(self, model_output) -> None:
        """Queue token-level KV slot copies for Q_reprefill jobs finishing this step.

        Called between execute_model() and update_from_output() — same timing as
        _maybe_auto_remap().  When a Q_reprefill request produces its single output
        token, we capture its block IDs (before blocks are freed) and compute the
        physical slot IDs for Q tokens in both Q_reprefill and main request.  The
        slot copy is deferred to the next step's _update_states() call, so it runs
        before the next forward pass (GPU data is still valid at those slots).
        """
        req_id_to_index = getattr(model_output, 'req_id_to_index', None)
        sampled = getattr(model_output, 'sampled_token_ids', None)
        if not req_id_to_index:
            return
        block_size = self.scheduler.block_size
        for qr_id, info in list(self._q_reprefill_map.items()):
            req = self.scheduler.requests.get(qr_id)
            if req is None:
                self._q_reprefill_map.pop(qr_id)
                continue
            idx = req_id_to_index.get(qr_id)
            if idx is None:
                continue  # Q_reprefill not scheduled this step
            new_tokens = sampled[idx] if sampled else []
            projected = req.num_output_tokens + len(new_tokens)
            if projected < 1:
                continue  # Q_reprefill hasn't produced its output token yet

            # Q_reprefill finishes this step — capture block IDs before freed.
            main_req_id     = info["main_req_id"]
            q_start_tok     = info["q_start_tok"]
            main_q_start    = info["main_q_start_pos"]
            q_len           = info["q_len"]

            qr_blocks_all = self.scheduler.kv_cache_manager.get_block_ids(qr_id)
            main_blocks_all = self.scheduler.kv_cache_manager.get_block_ids(main_req_id)
            if not qr_blocks_all or not main_blocks_all:
                logger.warning(
                    "[Q re-prefill] block IDs not available for qr=%s or main=%s",
                    qr_id, main_req_id)
                self._q_reprefill_map.pop(qr_id)
                continue
            qr_blk_ids   = list(qr_blocks_all[0])
            main_blk_ids = list(main_blocks_all[0])

            # Compute slot IDs for each Q token.
            src_slots: list[int] = []
            dst_slots: list[int] = []
            for i in range(q_len):
                # Source: Q_reprefill
                p_src = q_start_tok + i
                b_src = p_src // block_size
                if b_src < len(qr_blk_ids):
                    src_slots.append(qr_blk_ids[b_src] * block_size
                                     + p_src % block_size)
                # Destination: main request
                p_dst = main_q_start + i
                b_dst = p_dst // block_size
                if b_dst < len(main_blk_ids):
                    dst_slots.append(main_blk_ids[b_dst] * block_size
                                     + p_dst % block_size)

            if len(src_slots) == len(dst_slots) == q_len:
                self._pending_q_reprefill_slot_copies.append(
                    (src_slots, dst_slots))
                logger.info(
                    "[Q re-prefill] Queued %d slot copies: qr=%s → main=%s",
                    q_len, qr_id, main_req_id)
            else:
                logger.warning(
                    "[Q re-prefill] Slot count mismatch: src=%d dst=%d q_len=%d "
                    "for qr=%s → main=%s",
                    len(src_slots), len(dst_slots), q_len, qr_id, main_req_id)

            self._q_reprefill_map.pop(qr_id)

    def remap_blocks_for_request(self, main_req_id: str,
                                  d_prime_req_id: str) -> None:
        """Queue a GPU→GPU block remap after online D' prefill completes.

        Looks up D' request's allocated block IDs from the scheduler, then
        queues a (main_req_id, src_block_ids) entry.  On the next step() the
        worker will copy those blocks into main_req's pre-reserved PAD slots.

        Called via the REMAP_BLOCKS ZMQ message from the user-side pipeline
        after D' prefill job returns its first token.
        """
        req = self.scheduler.requests.get(d_prime_req_id)
        if req is None:
            logger.warning(
                "[KV remap] d_prime req %s not found in scheduler "
                "(already finished?)", d_prime_req_id)
            return
        all_block_ids = self.scheduler.kv_cache_manager.get_block_ids(
            d_prime_req_id)
        src_block_ids = list(all_block_ids[0])
        self._pending_block_remaps.append((main_req_id, src_block_ids))
        logger.info(
            "[KV remap] Queued block remap: d_prime=%s → main=%s (%d blocks)",
            d_prime_req_id, main_req_id, len(src_block_ids))

    def inject_kv_for_request(self, request_id: str,
                               doc_ids: list[str]) -> None:
        """Queue a mid-decode KV injection for an already-running request.

        Called either directly (InprocClient) or via the INJECT_KV ZMQ message
        (SyncMPClient / AsyncMPClient).  The injection is consumed on the next
        call to step() and forwarded to the worker via
        SchedulerOutput.mid_decode_kv_injections.
        """
        ext = self._load_external_kv(doc_ids)
        if ext is None:
            logger.warning(
                "[KV inject] inject_kv_for_request: could not load KV "
                "for req %s docs %s", request_id, doc_ids)
            return
        self._pending_mid_injections[request_id] = ext
        logger.info(
            "[KV inject] Queued mid-decode injection for req %s (%d docs, "
            "%d blocks)", request_id, len(doc_ids), ext.kv_blocks.shape[2])

    def preprocess_add_request(
            self, request: EngineCoreRequest) -> tuple[Request, int]:
        """Preprocess the request.

        This function could be directly used in input processing thread to allow
        request initialization running in parallel with Model forward
        """
        # Note on thread safety: no race condition.
        # `mm_receiver_cache` is reset at the end of LLMEngine init,
        # and will only be accessed in the input processing thread afterwards.
        if self.mm_receiver_cache is not None and request.mm_features:
            request.mm_features = (
                self.mm_receiver_cache.get_and_update_features(
                    request.mm_features))

        req = Request.from_engine_core_request(request,
                                               self.request_block_hasher)
        if req.use_structured_output:
            # Note on thread safety: no race condition.
            # `grammar_init` is only invoked in input processing thread. For
            # `structured_output_manager`, each request is independent and
            # grammar compilation is async. Scheduler always checks grammar
            # compilation status before scheduling request.
            self.structured_output_manager.grammar_init(req)

        # Dynamic KV injection (Level 1 + Level 2).
        # If the request carries doc IDs, load the precomputed KV from disk
        # and attach it to the request.  Also set num_computed_tokens so the
        # scheduler skips prefilling those token positions (Level 2: the
        # prompt must have that many PAD tokens at positions 0..N-1).
        extra = (request.sampling_params.extra_args
                 if request.sampling_params else None)

        # Level 4: D' prefill-only job.
        # Prompt is [PAD × pad_blocks*block_size][D'_text].
        # num_computed_tokens skips the PAD prefix so D' K vectors get
        # RoPE(pad_blocks*block_size .. pad_blocks*block_size + |D'| - 1).
        # NOTE: _d_prime_auto_remap is populated in add_request() (main
        # thread) rather than here (socket thread) to avoid a race where
        # _maybe_auto_remap sees the entry before the request is in the
        # scheduler.
        if extra and "_kv_target_req_id" in extra:
            pad_blocks  = int(extra.get("_d_prime_pad_blocks", 0))
            block_size  = self.scheduler.block_size
            req.num_computed_tokens = pad_blocks * block_size
            logger.info(
                "[KV remap] D' prefill job %s: target=%s, pad_blocks=%d, "
                "num_computed_tokens=%d",
                req.request_id, str(extra["_kv_target_req_id"]),
                pad_blocks, req.num_computed_tokens)

        if extra and "_kv_doc_ids" in extra:
            doc_ids = extra["_kv_doc_ids"]
            ext = self._load_external_kv(doc_ids)
            if ext is not None:
                req.external_kv_blocks = ext
                req.num_precomputed_tokens = ext.num_tokens
                # Level 2: tell the scheduler these positions are already in
                # the KV cache so it skips their prefill.
                req.num_computed_tokens = ext.num_tokens
                logger.info(
                    "[KV inject] req %s: loaded KV for %d docs, "
                    "num_precomputed_tokens=%d, num_computed_tokens=%d",
                    req.request_id, len(doc_ids), ext.num_tokens,
                    req.num_computed_tokens)

        return req, request.current_wave


class EngineCoreProc(EngineCore):
    """ZMQ-wrapper for running EngineCore in background process."""

    ENGINE_CORE_DEAD = b'ENGINE_CORE_DEAD'

    def __init__(
        self,
        vllm_config: VllmConfig,
        local_client: bool,
        handshake_address: str,
        executor_class: type[Executor],
        log_stats: bool,
        client_handshake_address: Optional[str] = None,
        engine_index: int = 0,
    ):
        self.input_queue = queue.Queue[tuple[EngineCoreRequestType, Any]]()
        self.output_queue = queue.Queue[Union[tuple[int, EngineCoreOutputs],
                                              bytes]]()
        executor_fail_callback = lambda: self.input_queue.put_nowait(
            (EngineCoreRequestType.EXECUTOR_FAILED, b''))

        self.engine_index = engine_index
        identity = self.engine_index.to_bytes(length=2, byteorder="little")
        self.engines_running = False

        with self._perform_handshakes(handshake_address, identity,
                                      local_client, vllm_config,
                                      client_handshake_address) as addresses:
            self.client_count = len(addresses.outputs)

            # Set up data parallel environment.
            self.has_coordinator = addresses.coordinator_output is not None
            self.frontend_stats_publish_address = (
                addresses.frontend_stats_publish_address)
            logger.debug("Has DP Coordinator: %s, stats publish address: %s",
                         self.has_coordinator,
                         self.frontend_stats_publish_address)
            # Only publish request queue stats to coordinator for "internal"
            # and "hybrid" LB modes .
            self.publish_dp_lb_stats = (
                self.has_coordinator
                and not vllm_config.parallel_config.data_parallel_external_lb)

            self._init_data_parallel(vllm_config)

            super().__init__(vllm_config, executor_class, log_stats,
                             executor_fail_callback)

            # Background Threads and Queues for IO. These enable us to
            # overlap ZMQ socket IO with GPU since they release the GIL,
            # and to overlap some serialization/deserialization with the
            # model forward pass.
            # Threads handle Socket <-> Queues and core_busy_loop uses Queue.
            ready_event = threading.Event()
            input_thread = threading.Thread(target=self.process_input_sockets,
                                            args=(addresses.inputs,
                                                  addresses.coordinator_input,
                                                  identity, ready_event),
                                            daemon=True)
            input_thread.start()

            self.output_thread = threading.Thread(
                target=self.process_output_sockets,
                args=(addresses.outputs, addresses.coordinator_output,
                      self.engine_index),
                daemon=True)
            self.output_thread.start()

            # Don't complete handshake until DP coordinator ready message is
            # received.
            while not ready_event.wait(timeout=10):
                if not input_thread.is_alive():
                    raise RuntimeError(
                        "Input socket thread died during startup")
                assert addresses.coordinator_input is not None
                logger.info("Waiting for READY message from DP Coordinator...")

        # Mark the startup heap as static so that it's ignored by GC.
        # Reduces pause times of oldest generation collections.
        gc.collect()
        gc.freeze()

    @contextmanager
    def _perform_handshakes(
        self,
        handshake_address: str,
        identity: bytes,
        local_client: bool,
        vllm_config: VllmConfig,
        client_handshake_address: Optional[str],
    ) -> Generator[EngineZmqAddresses, None, None]:
        """
        Perform startup handshakes.

        For DP=1 or offline mode, this is with the colocated front-end process.

        For DP>1 with internal load-balancing this is with the shared front-end
        process which may reside on a different node.

        For DP>1 with external or hybrid load-balancing, two handshakes are
        performed:
            - With the rank 0 front-end process which retrieves the
              DP Coordinator ZMQ addresses and DP process group address.
            - With the colocated front-end process which retrieves the
              client input/output socket addresses.
        with the exception of the rank 0 and colocated engines themselves which
        don't require the second handshake.

        Here, "front-end" process can mean the process containing the engine
        core client (which is the API server process in the case the API
        server is not scaled out), OR the launcher process running the
        run_multi_api_server() function in serve.py.
        """
        input_ctx = zmq.Context()
        is_local = local_client and client_handshake_address is None
        headless = not local_client
        handshake = self._perform_handshake(input_ctx, handshake_address,
                                            identity, is_local, headless,
                                            vllm_config,
                                            vllm_config.parallel_config)
        if client_handshake_address is None:
            with handshake as addresses:
                yield addresses
        else:
            assert local_client
            local_handshake = self._perform_handshake(
                input_ctx, client_handshake_address, identity, True, False,
                vllm_config)
            with handshake as addresses, local_handshake as client_addresses:
                addresses.inputs = client_addresses.inputs
                addresses.outputs = client_addresses.outputs
                yield addresses

        # Update config which may have changed from the handshake
        vllm_config.__post_init__()

    @contextmanager
    def _perform_handshake(
        self,
        ctx: zmq.Context,
        handshake_address: str,
        identity: bytes,
        local_client: bool,
        headless: bool,
        vllm_config: VllmConfig,
        parallel_config_to_update: Optional[ParallelConfig] = None,
    ) -> Generator[EngineZmqAddresses, None, None]:
        with make_zmq_socket(ctx,
                             handshake_address,
                             zmq.DEALER,
                             identity=identity,
                             linger=5000,
                             bind=False) as handshake_socket:
            # Register engine with front-end.
            addresses = self.startup_handshake(handshake_socket, local_client,
                                               headless,
                                               parallel_config_to_update)
            yield addresses

            # Send ready message.
            num_gpu_blocks = vllm_config.cache_config.num_gpu_blocks
            # We pass back the coordinator stats update address here for the
            # external LB case for our colocated front-end to use (coordinator
            # only runs with rank 0).
            dp_stats_address = self.frontend_stats_publish_address
            handshake_socket.send(
                msgspec.msgpack.encode({
                    "status": "READY",
                    "local": local_client,
                    "headless": headless,
                    "num_gpu_blocks": num_gpu_blocks,
                    "dp_stats_address": dp_stats_address,
                }))

    @staticmethod
    def startup_handshake(
        handshake_socket: zmq.Socket,
        local_client: bool,
        headless: bool,
        parallel_config: Optional[ParallelConfig] = None,
    ) -> EngineZmqAddresses:

        # Send registration message.
        handshake_socket.send(
            msgspec.msgpack.encode({
                "status": "HELLO",
                "local": local_client,
                "headless": headless,
            }))

        # Receive initialization message.
        logger.info("Waiting for init message from front-end.")
        if not handshake_socket.poll(timeout=HANDSHAKE_TIMEOUT_MINS * 60_000):
            raise RuntimeError("Did not receive response from front-end "
                               f"process within {HANDSHAKE_TIMEOUT_MINS} "
                               f"minutes")
        init_bytes = handshake_socket.recv()
        init_message: EngineHandshakeMetadata = msgspec.msgpack.decode(
            init_bytes, type=EngineHandshakeMetadata)
        logger.debug("Received init message: %s", init_message)

        if parallel_config is not None:
            for key, value in init_message.parallel_config.items():
                setattr(parallel_config, key, value)

        return init_message.addresses

    @staticmethod
    def run_engine_core(*args,
                        dp_rank: int = 0,
                        local_dp_rank: int = 0,
                        **kwargs):
        """Launch EngineCore busy loop in background process."""

        # Signal handler used for graceful termination.
        # SystemExit exception is only raised once to allow this and worker
        # processes to terminate without error
        shutdown_requested = False

        # Ensure we can serialize transformer config after spawning
        maybe_register_config_serialize_by_value()

        def signal_handler(signum, frame):
            nonlocal shutdown_requested
            if not shutdown_requested:
                shutdown_requested = True
                raise SystemExit()

        # Either SIGTERM or SIGINT will terminate the engine_core
        signal.signal(signal.SIGTERM, signal_handler)
        signal.signal(signal.SIGINT, signal_handler)

        engine_core: Optional[EngineCoreProc] = None
        try:
            parallel_config: ParallelConfig = kwargs[
                "vllm_config"].parallel_config
            if parallel_config.data_parallel_size > 1 or dp_rank > 0:
                set_process_title("EngineCore", f"DP{dp_rank}")
                decorate_logs()
                # Set data parallel rank for this engine process.
                parallel_config.data_parallel_rank = dp_rank
                parallel_config.data_parallel_rank_local = local_dp_rank
                engine_core = DPEngineCoreProc(*args, **kwargs)
            else:
                set_process_title("EngineCore")
                decorate_logs()
                engine_core = EngineCoreProc(*args, **kwargs)

            engine_core.run_busy_loop()

        except SystemExit:
            logger.debug("EngineCore exiting.")
            raise
        except Exception as e:
            if engine_core is None:
                logger.exception("EngineCore failed to start.")
            else:
                logger.exception("EngineCore encountered a fatal error.")
                engine_core._send_engine_dead()
            raise e
        finally:
            if engine_core is not None:
                engine_core.shutdown()

    def _init_data_parallel(self, vllm_config: VllmConfig):
        pass

    def run_busy_loop(self):
        """Core busy loop of the EngineCore."""

        # Loop until process is sent a SIGINT or SIGTERM
        while True:
            # 1) Poll the input queue until there is work to do.
            self._process_input_queue()
            # 2) Step the engine core and return the outputs.
            self._process_engine_step()

    def _process_input_queue(self):
        """Exits when an engine step needs to be performed."""

        waited = False
        while not self.engines_running and not self.scheduler.has_requests() \
                and not self.batch_queue:
            if logger.isEnabledFor(DEBUG) and self.input_queue.empty():
                logger.debug("EngineCore waiting for work.")
                waited = True
            req = self.input_queue.get()
            self._handle_client_request(*req)

        if waited:
            logger.debug("EngineCore loop active.")

        # Handle any more client requests.
        while not self.input_queue.empty():
            req = self.input_queue.get_nowait()
            self._handle_client_request(*req)

    def _process_engine_step(self) -> bool:
        """Called only when there are unfinished local requests."""

        # Step the engine core.
        outputs, model_executed = self.step_fn()
        # Put EngineCoreOutputs into the output queue.
        for output in (outputs.items() if outputs else ()):
            self.output_queue.put_nowait(output)
        # Post-step hook.
        self.post_step(model_executed)

        return model_executed

    def _handle_client_request(self, request_type: EngineCoreRequestType,
                               request: Any) -> None:
        """Dispatch request from client."""

        if request_type == EngineCoreRequestType.ADD:
            req, request_wave = request
            self.add_request(req, request_wave)
        elif request_type == EngineCoreRequestType.ABORT:
            self.abort_requests(request)
        elif request_type == EngineCoreRequestType.UTILITY:
            client_idx, call_id, method_name, args = request
            output = UtilityOutput(call_id)
            try:
                method = getattr(self, method_name)
                result = method(*self._convert_msgspec_args(method, args))
                output.result = UtilityResult(result)
            except BaseException as e:
                logger.exception("Invocation of %s method failed", method_name)
                output.failure_message = (f"Call to {method_name} method"
                                          f" failed: {str(e)}")
            self.output_queue.put_nowait(
                (client_idx, EngineCoreOutputs(utility_output=output)))
        elif request_type == EngineCoreRequestType.INJECT_KV:
            request_id, doc_ids = request
            self.inject_kv_for_request(request_id, doc_ids)
        elif request_type == EngineCoreRequestType.REMAP_BLOCKS:
            main_req_id, d_prime_req_id = request
            self.remap_blocks_for_request(main_req_id, d_prime_req_id)
        elif request_type == EngineCoreRequestType.EXECUTOR_FAILED:
            raise RuntimeError("Executor failed.")
        else:
            logger.error("Unrecognized input request type encountered: %s",
                         request_type)

    @staticmethod
    def _convert_msgspec_args(method, args):
        """If a provided arg type doesn't match corresponding target method
         arg type, try converting to msgspec object."""
        if not args:
            return args
        arg_types = signature(method).parameters.values()
        assert len(args) <= len(arg_types)
        return tuple(
            msgspec.convert(v, type=p.annotation) if isclass(p.annotation)
            and issubclass(p.annotation, msgspec.Struct)
            and not isinstance(v, p.annotation) else v
            for v, p in zip(args, arg_types))

    def _send_engine_dead(self):
        """Send EngineDead status to the EngineCoreClient."""

        # Put ENGINE_CORE_DEAD in the queue.
        self.output_queue.put_nowait(EngineCoreProc.ENGINE_CORE_DEAD)

        # Wait until msg sent by the daemon before shutdown.
        self.output_thread.join(timeout=5.0)
        if self.output_thread.is_alive():
            logger.fatal("vLLM shutdown signal from EngineCore failed "
                         "to send. Please report this issue.")

    def process_input_sockets(self, input_addresses: list[str],
                              coord_input_address: Optional[str],
                              identity: bytes, ready_event: threading.Event):
        """Input socket IO thread."""

        # Msgpack serialization decoding.
        add_request_decoder = MsgpackDecoder(EngineCoreRequest)
        generic_decoder = MsgpackDecoder()

        with ExitStack() as stack, zmq.Context() as ctx:
            input_sockets = [
                stack.enter_context(
                    make_zmq_socket(ctx,
                                    input_address,
                                    zmq.DEALER,
                                    identity=identity,
                                    bind=False))
                for input_address in input_addresses
            ]
            if coord_input_address is None:
                coord_socket = None
            else:
                coord_socket = stack.enter_context(
                    make_zmq_socket(ctx,
                                    coord_input_address,
                                    zmq.XSUB,
                                    identity=identity,
                                    bind=False))
                # Send subscription message to coordinator.
                coord_socket.send(b'\x01')

            # Register sockets with poller.
            poller = zmq.Poller()
            for input_socket in input_sockets:
                # Send initial message to each input socket - this is required
                # before the front-end ROUTER socket can send input messages
                # back to us.
                input_socket.send(b'')
                poller.register(input_socket, zmq.POLLIN)

            if coord_socket is not None:
                # Wait for ready message from coordinator.
                assert coord_socket.recv() == b"READY"
                poller.register(coord_socket, zmq.POLLIN)

            ready_event.set()
            del ready_event
            while True:
                for input_socket, _ in poller.poll():
                    # (RequestType, RequestData)
                    type_frame, *data_frames = input_socket.recv_multipart(
                        copy=False)
                    request_type = EngineCoreRequestType(
                        bytes(type_frame.buffer))

                    # Deserialize the request data.
                    if request_type == EngineCoreRequestType.ADD:
                        request = add_request_decoder.decode(data_frames)
                        request = self.preprocess_add_request(request)
                    else:
                        request = generic_decoder.decode(data_frames)

                    # Push to input queue for core busy loop.
                    self.input_queue.put_nowait((request_type, request))

    def process_output_sockets(self, output_paths: list[str],
                               coord_output_path: Optional[str],
                               engine_index: int):
        """Output socket IO thread."""

        # Msgpack serialization encoding.
        encoder = MsgpackEncoder()
        # Send buffers to reuse.
        reuse_buffers: list[bytearray] = []
        # Keep references to outputs and buffers until zmq is finished
        # with them (outputs may contain tensors/np arrays whose
        # backing buffers were extracted for zero-copy send).
        pending = deque[tuple[zmq.MessageTracker, Any, bytearray]]()

        # We must set linger to ensure the ENGINE_CORE_DEAD
        # message is sent prior to closing the socket.
        with ExitStack() as stack, zmq.Context() as ctx:
            sockets = [
                stack.enter_context(
                    make_zmq_socket(ctx, output_path, zmq.PUSH, linger=4000))
                for output_path in output_paths
            ]
            coord_socket = stack.enter_context(
                make_zmq_socket(
                    ctx, coord_output_path, zmq.PUSH, bind=False,
                    linger=4000)) if coord_output_path is not None else None
            max_reuse_bufs = len(sockets) + 1

            while True:
                output = self.output_queue.get()
                if output == EngineCoreProc.ENGINE_CORE_DEAD:
                    for socket in sockets:
                        socket.send(output)
                    break
                assert not isinstance(output, bytes)
                client_index, outputs = output
                outputs.engine_index = engine_index

                if client_index == -1:
                    # Don't reuse buffer for coordinator message
                    # which will be very small.
                    assert coord_socket is not None
                    coord_socket.send_multipart(encoder.encode(outputs))
                    continue

                # Reclaim buffers that zmq is finished with.
                while pending and pending[-1][0].done:
                    reuse_buffers.append(pending.pop()[2])

                buffer = reuse_buffers.pop() if reuse_buffers else bytearray()
                buffers = encoder.encode_into(outputs, buffer)
                tracker = sockets[client_index].send_multipart(buffers,
                                                               copy=False,
                                                               track=True)
                if not tracker.done:
                    ref = outputs if len(buffers) > 1 else None
                    pending.appendleft((tracker, ref, buffer))
                elif len(reuse_buffers) < max_reuse_bufs:
                    # Limit the number of buffers to reuse.
                    reuse_buffers.append(buffer)


class DPEngineCoreProc(EngineCoreProc):
    """ZMQ-wrapper for running EngineCore in background process
    in a data parallel context."""

    def __init__(
        self,
        vllm_config: VllmConfig,
        local_client: bool,
        handshake_address: str,
        executor_class: type[Executor],
        log_stats: bool,
        client_handshake_address: Optional[str] = None,
    ):
        # Counts forward-passes of the model so that we can synchronize
        # finished with DP peers every N steps.
        self.step_counter = 0
        self.current_wave = 0
        self.last_counts = (0, 0)

        # Initialize the engine.
        dp_rank = vllm_config.parallel_config.data_parallel_rank
        super().__init__(vllm_config, local_client, handshake_address,
                         executor_class, log_stats, client_handshake_address,
                         dp_rank)

    def _init_data_parallel(self, vllm_config: VllmConfig):

        # Configure GPUs and stateless process group for data parallel.
        dp_rank = vllm_config.parallel_config.data_parallel_rank
        dp_size = vllm_config.parallel_config.data_parallel_size
        local_dp_rank = vllm_config.parallel_config.data_parallel_rank_local

        assert dp_size > 1
        assert 0 <= local_dp_rank <= dp_rank < dp_size

        if vllm_config.kv_transfer_config is not None:
            # modify the engine_id and append the local_dp_rank to it to ensure
            # that the kv_transfer_config is unique for each DP rank.
            vllm_config.kv_transfer_config.engine_id = (
                f"{vllm_config.kv_transfer_config.engine_id}_dp{local_dp_rank}"
            )
            logger.debug("Setting kv_transfer_config.engine_id to %s",
                         vllm_config.kv_transfer_config.engine_id)

        self.dp_rank = dp_rank
        self.dp_group = vllm_config.parallel_config.stateless_init_dp_group()

    def shutdown(self):
        super().shutdown()
        if dp_group := getattr(self, "dp_group", None):
            stateless_destroy_torch_distributed_process_group(dp_group)

    def add_request(self, request: Request, request_wave: int = 0):
        if self.has_coordinator and request_wave != self.current_wave:
            if request_wave > self.current_wave:
                self.current_wave = request_wave
            elif not self.engines_running:
                # Request received for an already-completed wave, notify
                # front-end that we need to start the next one.
                self.output_queue.put_nowait(
                    (-1, EngineCoreOutputs(start_wave=self.current_wave)))

        super().add_request(request, request_wave)

    def _handle_client_request(self, request_type: EngineCoreRequestType,
                               request: Any) -> None:
        if request_type == EngineCoreRequestType.START_DP_WAVE:
            new_wave, exclude_eng_index = request
            if exclude_eng_index != self.engine_index and (
                    new_wave >= self.current_wave):
                self.current_wave = new_wave
                if not self.engines_running:
                    logger.debug("EngineCore starting idle loop for wave %d.",
                                 new_wave)
                    self.engines_running = True
        else:
            super()._handle_client_request(request_type, request)

    def _maybe_publish_request_counts(self):
        if not self.publish_dp_lb_stats:
            return

        # Publish our request counts (if they've changed).
        counts = self.scheduler.get_request_counts()
        if counts != self.last_counts:
            self.last_counts = counts
            stats = SchedulerStats(*counts,
                                   step_counter=self.step_counter,
                                   current_wave=self.current_wave)
            self.output_queue.put_nowait(
                (-1, EngineCoreOutputs(scheduler_stats=stats)))

    def run_busy_loop(self):
        """Core busy loop of the EngineCore for data parallel case."""

        # Loop until process is sent a SIGINT or SIGTERM
        while True:
            # 1) Poll the input queue until there is work to do.
            self._process_input_queue()

            # 2) Step the engine core.
            executed = self._process_engine_step()
            self._maybe_publish_request_counts()

            local_unfinished_reqs = self.scheduler.has_unfinished_requests()
            if not executed:
                if not local_unfinished_reqs and not self.engines_running:
                    # All engines are idle.
                    continue

                # We are in a running state and so must execute a dummy pass
                # if the model didn't execute any ready requests.
                self.execute_dummy_batch()

            # 3) All-reduce operation to determine global unfinished reqs.
            self.engines_running = self._has_global_unfinished_reqs(
                local_unfinished_reqs)

            if not self.engines_running:
                if self.dp_rank == 0 or not self.has_coordinator:
                    # Notify client that we are pausing the loop.
                    logger.debug("Wave %d finished, pausing engine loop.",
                                 self.current_wave)
                    # In the coordinator case, dp rank 0 sends updates to the
                    # coordinator. Otherwise (offline spmd case), each rank
                    # sends the update to its colocated front-end process.
                    client_index = -1 if self.has_coordinator else 0
                    self.output_queue.put_nowait(
                        (client_index,
                         EngineCoreOutputs(wave_complete=self.current_wave)))
                # Increment wave count and reset step counter.
                self.current_wave += 1
                self.step_counter = 0

    def _has_global_unfinished_reqs(self, local_unfinished: bool) -> bool:

        # Optimization - only perform finish-sync all-reduce every 32 steps.
        self.step_counter += 1
        if self.step_counter % 32 != 0:
            return True

        return ParallelConfig.has_unfinished_dp(self.dp_group,
                                                local_unfinished)

    def reinitialize_distributed(
            self, reconfig_request: ReconfigureDistributedRequest) -> None:
        stateless_destroy_torch_distributed_process_group(self.dp_group)
        self.shutdown()

        parallel_config = self.vllm_config.parallel_config
        old_dp_size = parallel_config.data_parallel_size
        parallel_config.data_parallel_size = \
            reconfig_request.new_data_parallel_size
        if reconfig_request.new_data_parallel_rank != -1:
            parallel_config.data_parallel_rank = \
                reconfig_request.new_data_parallel_rank
        # local rank specifies device visibility, it should not be changed
        assert reconfig_request.new_data_parallel_rank_local == \
            ReconfigureRankType.KEEP_CURRENT_RANK
        parallel_config.data_parallel_master_ip = \
            reconfig_request.new_data_parallel_master_ip
        parallel_config.data_parallel_master_port = \
            reconfig_request.new_data_parallel_master_port
        if reconfig_request.new_data_parallel_rank != -2:
            self.dp_rank = parallel_config.data_parallel_rank
            self.dp_group = parallel_config.stateless_init_dp_group()
        reconfig_request.new_data_parallel_master_port = \
            parallel_config.data_parallel_master_port

        self.model_executor.reinitialize_distributed(reconfig_request)
        if reconfig_request.new_data_parallel_size > old_dp_size:
            assert self.available_gpu_memory_for_kv_cache > 0
            # pass available_gpu_memory_for_kv_cache from existing
            # engine-cores to new engine-cores so they can directly
            # use it in _initialize_kv_caches() rather than profiling.
            ParallelConfig.sync_kv_cache_memory_size(
                self.dp_group, self.available_gpu_memory_for_kv_cache)
            # NOTE(yongji): newly joined workers require dummy_run even
            # CUDA graph is not used
            self.model_executor.collective_rpc("compile_or_warm_up_model")
        if reconfig_request.new_data_parallel_rank == \
        ReconfigureRankType.SHUTDOWN_CURRENT_RANK:
            self.shutdown()
            logger.info("DPEngineCoreProc %s shutdown", self.dp_rank)
        else:
            logger.info("Distributed environment reinitialized for DP rank %s",
                        self.dp_rank)


class DPEngineCoreActor(DPEngineCoreProc):
    """
    Ray actor for running EngineCore in a data parallel context
    """

    def __init__(
        self,
        vllm_config: VllmConfig,
        local_client: bool,
        addresses: EngineZmqAddresses,
        executor_class: type[Executor],
        log_stats: bool,
        dp_rank: int = 0,
        local_dp_rank: int = 0,
    ):
        self.addresses = addresses
        vllm_config.parallel_config.data_parallel_rank = dp_rank
        vllm_config.parallel_config.data_parallel_rank_local = \
            local_dp_rank

        # Set CUDA_VISIBLE_DEVICES as early as possible in actor life cycle
        # NOTE: in MP we set CUDA_VISIBLE_DEVICES at process creation time,
        # and this cannot be done in the same way for Ray because:
        # 1) Ray manages life cycle of all ray workers (including
        # DPEngineCoreActor)
        # 2) Ray sets CUDA_VISIBLE_DEVICES based on num_gpus configuration
        # To bypass 2, we need to also set
        # RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES, but vLLM workers created
        # thereafter would have CUDA_VISIBLE_DEVICES set, which is sticky:
        # https://github.com/ray-project/ray/blob/e752fc319ddedd9779a0989b6d3613909bad75c9/python/ray/_private/worker.py#L456 # noqa: E501
        # This is problematic because when the vLLM worker (a Ray actor)
        # executes a task, it indexes into the sticky CUDA_VISIBLE_DEVICES
        # rather than directly using the GPU ID, potentially resulting in
        # index out of bounds error. See:
        # https://github.com/ray-project/ray/pull/40461/files#diff-31e8159767361e4bc259b6d9883d9c0d5e5db780fcea4a52ead4ee3ee4a59a78R1860 # noqa: E501
        # and get_accelerator_ids_for_accelerator_resource() in worker.py
        # of ray.
        self._set_visible_devices(vllm_config, local_dp_rank)

        super().__init__(vllm_config, local_client, "", executor_class,
                         log_stats)

    def _set_visible_devices(self, vllm_config: VllmConfig,
                             local_dp_rank: int):
        from vllm.platforms import current_platform
        if current_platform.is_xpu():
            pass
        else:
            device_control_env_var = current_platform.device_control_env_var
            self._set_cuda_visible_devices(vllm_config, local_dp_rank,
                                           device_control_env_var)

    def _set_cuda_visible_devices(self, vllm_config: VllmConfig,
                                  local_dp_rank: int,
                                  device_control_env_var: str):
        world_size = vllm_config.parallel_config.world_size
        # Set CUDA_VISIBLE_DEVICES or equivalent.
        try:
            value = get_device_indices(device_control_env_var, local_dp_rank,
                                       world_size)
            os.environ[device_control_env_var] = value
        except IndexError as e:
            raise Exception(
                f"Error setting {device_control_env_var}: "
                f"local range: [{local_dp_rank * world_size}, "
                f"{(local_dp_rank + 1) * world_size}) "
                f"base value: \"{os.getenv(device_control_env_var)}\"") from e

    @contextmanager
    def _perform_handshakes(self, handshake_address: str, identity: bytes,
                            local_client: bool, vllm_config: VllmConfig,
                            client_handshake_address: Optional[str]):
        """
        For Ray, we don't need to actually perform handshake.
        All addresses information is known before the actor creation.
        Therefore, we simply yield these addresses.
        """
        yield self.addresses

    def wait_for_init(self):
        """
        Wait until the engine core is initialized.

        This is just an empty method. When ray.get() on this method
        (or any other method of the actor) returns, it is guaranteed
        that actor creation (i.e., __init__) is complete.
        """
        pass

    def run(self):
        """
        Run the engine core busy loop.
        """
        try:
            self.run_busy_loop()
        except SystemExit:
            logger.debug("EngineCore exiting.")
            raise
        except Exception:
            logger.exception("EngineCore encountered a fatal error.")
            raise
        finally:
            self.shutdown()
