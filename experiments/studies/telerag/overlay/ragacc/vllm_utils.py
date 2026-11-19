"""vLLM backend for TeleRAG, replacing sglang_utils.py.

Targets vanilla vLLM 0.11.0. The interface mirrors sglang_utils:

- load_model() returns (engine, tokenizer).
- prepare_synthetic_llm_inputs_batch() builds the synthetic inputs: token id 1
  repeated input_len times, the same as the SGLang version.
- sim_generate_batch() reproduces the SGLang flow in
  RAGAccLLM.llm_sim_generate_batch: one extend (prefill) step, then
  max(output_lens) decode steps over the whole batch, greedy, with no EOS
  stop. Every request therefore produces max(output_lens) + 1 tokens.

The SGLang flow also returned the fp32 next-token logits of every step to the
caller. They travel back to the RAG service over ZMQ, so their serialization is
part of the LLM time TeleRAG measures. sim_generate_batch() returns tensors of
the same shape on the GPU so that cost is kept. Set
TELERAG_LOGITS_PAYLOAD=0 to return nothing instead.

Prefix caching is off. The SGLang ModelRunner was driven without a radix
cache, and the synthetic prompts are all the same token, so a prefix cache
would turn every prefill into a cache hit.
"""
import argparse
import dataclasses
import os

import torch


@dataclasses.dataclass
class LLMServerArgs:
    """The SGLang ServerArgs fields TeleRAG reads, under the same flag names,
    so the original launch scripts run unchanged."""
    model_path: str | None = None
    tokenizer_path: str | None = None
    tokenizer_mode: str = "auto"
    trust_remote_code: bool = False
    context_length: int | None = None
    mem_fraction_static: float | None = None
    tp_size: int = 1
    dtype: str = "auto"
    # vLLM only. Sizes the KV cache directly instead of profiling free memory,
    # which is unreliable while the retrieval service allocates on the same GPU.
    kv_cache_memory_bytes: int | None = None
    enforce_eager: bool = False

    @staticmethod
    def add_cli_args(parser: argparse.ArgumentParser):
        parser.add_argument('--model-path', type=str, default=None)
        parser.add_argument('--tokenizer-path', type=str, default=None)
        parser.add_argument('--tokenizer-mode', type=str, default="auto",
                            choices=["auto", "slow"])
        parser.add_argument('--trust-remote-code', action='store_true', default=False)
        parser.add_argument('--context-length', type=int, default=None)
        parser.add_argument('--mem-fraction-static', type=float, default=None,
                            help='Passed to vLLM as gpu_memory_utilization.')
        parser.add_argument('--tp-size', type=int, default=1)
        parser.add_argument('--dtype', type=str, default="auto",
                            choices=["auto", "half", "float16", "bfloat16", "float", "float32"])
        parser.add_argument('--kv-cache-memory-bytes', type=int, default=None)
        parser.add_argument('--enforce-eager', action='store_true', default=False)

    @classmethod
    def from_cli_args(cls, args: argparse.Namespace):
        attrs = [attr.name for attr in dataclasses.fields(cls)]
        server_args = cls(**{attr: getattr(args, attr) for attr in attrs})
        # Same defaults as SGLang ServerArgs.__post_init__ (tp_size 1).
        if server_args.tokenizer_path is None:
            server_args.tokenizer_path = server_args.model_path
        if server_args.mem_fraction_static is None:
            server_args.mem_fraction_static = 0.88
        return server_args


def load_model(server_args, tp_rank=0, nccl_port=None):
    assert server_args.tp_size <= 1, "Only support one GPU as now"
    from vllm import LLM

    kwargs = dict(
        model=server_args.model_path,
        tokenizer=server_args.tokenizer_path,
        tokenizer_mode=server_args.tokenizer_mode,
        trust_remote_code=server_args.trust_remote_code,
        dtype=server_args.dtype,
        max_model_len=server_args.context_length,
        tensor_parallel_size=1,
        gpu_memory_utilization=server_args.mem_fraction_static,
        enable_prefix_caching=False,
        enforce_eager=server_args.enforce_eager,
    )
    if server_args.kv_cache_memory_bytes is not None:
        kwargs["kv_cache_memory_bytes"] = server_args.kv_cache_memory_bytes
    llm = LLM(**kwargs)
    tokenizer = llm.get_tokenizer()
    return llm, tokenizer


def prepare_synthetic_llm_inputs_batch(
        batch_size: int,
        input_lens: list[int],
        output_lens: list[int],
        skip_output: bool = False,
    ):
    """Synthetic prompts (token id 1 x input_len). The SGLang version returned
    Req objects; the LLM service never used them, so plain token lists are
    returned here."""
    assert len(input_lens) == batch_size
    assert len(output_lens) == batch_size
    return [[1] * int(input_len) for input_len in input_lens]


def sim_generate_batch(llm, batch_size, input_lens, output_lens):
    from vllm import SamplingParams
    from vllm.inputs import TokensPrompt

    input_ids = prepare_synthetic_llm_inputs_batch(batch_size, input_lens, output_lens)
    max_output_len = max(output_lens)
    sampling_params = SamplingParams(
        temperature=0,
        max_tokens=max_output_len + 1,
        ignore_eos=True,
        detokenize=False,
    )
    llm.generate(
        [TokensPrompt(prompt_token_ids=ids) for ids in input_ids],
        sampling_params, use_tqdm=False,
    )

    if os.environ.get("TELERAG_LOGITS_PAYLOAD", "1") == "0":
        return []
    vocab_size = llm.llm_engine.model_config.get_vocab_size()
    return [torch.empty(batch_size, vocab_size, dtype=torch.float32, device="cuda")
            for _ in range(max_output_len + 1)]
