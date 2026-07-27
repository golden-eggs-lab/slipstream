# SPDX-License-Identifier: Apache-2.0
# Dynamic KV Injection — custom addition for RAG research
#
# [★ADOPTED — this module IS Slipstream's core KV-injection mechanism (paper §4.2,
# mid-decode context integration): it writes externally-computed D' KV into vLLM's paged
# cache at the reserved PAD blocks. Entirely on the adopted path — no dev-only options here.]
"""
KV Injection Support
====================
This module provides data structures and the core utility that writes
externally precomputed KV tensors into vLLM's paged KV cache.

Design
------
The caller (gpu_model_runner) holds a reference to the live KV cache
tensors (self.kv_caches).  The layout of each tensor is:

    kv_caches[i]  -- i-th attention layer
    shape: [2, num_blocks, block_size, num_kv_heads, head_size]
    dim 0: 0 = K, 1 = V

ExternalKVBlocks is attached to a Request via
    request.external_kv_blocks: Optional["ExternalKVBlocks"]

When gpu_model_runner._update_states() processes a NEW request that
carries external_kv_blocks, it calls write_kv_to_cache() which:
    1. Iterates over each (layer, block_idx) in the precomputed tensor.
    2. Writes K and V slices into the target block IDs that were
       pre-allocated by the scheduler.
    3. Marks the ExternalKVBlocks as consumed so the write happens
       exactly once.

Position embeddings
-------------------
Precomputed KV tensors must be generated at the SAME token positions
that the prompt will use.  The safest strategy:

    * Documents are always placed at the beginning of the prompt.
    * precompute_kv.py encodes documents starting at position 0.
    * The live prompt is constructed with the same document order and
      uses the same position range [0 .. sum(doc_lengths) - 1].
    * This guarantees RoPE consistency between offline and online KV.

Block ID assignment
-------------------
The scheduler allocates N = num_doc_blocks *free* blocks for the request
BEFORE the first decode step (via the existing allocate_slots path).
Those block IDs are stored in request.block_ids (prepended).  We only
need to write the actual tensor data into those slots here.
"""

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Optional

import torch

if TYPE_CHECKING:
    pass


@dataclass
class ExternalKVBlocks:
    """
    Precomputed KV tensor payload carried by a Request.

    Attributes
    ----------
    kv_blocks : Tensor
        Shape [num_layers, 2, num_blocks, block_size, num_kv_heads, head_size].
        Produced by precompute_kv.py; must already be on the same device as
        the model (or this class will move it on first access).
    target_block_ids : list[int]
        The consecutive paged-attention block IDs that were pre-allocated
        by the scheduler to receive this KV data.  Length == num_blocks.
    num_tokens : int
        Number of real tokens in the last block (the rest are padding).
    consumed : bool
        Set to True after write_kv_to_cache() runs so the write is idempotent.
    """

    kv_blocks: torch.Tensor          # [L, 2, B, block_size, H, d]
    target_block_ids: list[int]       # len == num_blocks (dim 2 of kv_blocks)
    num_tokens: int                   # real tokens in the document
    consumed: bool = field(default=False, init=False)

    def to(self, device: torch.device) -> "ExternalKVBlocks":
        """Move kv_blocks to device in-place and return self."""
        if self.kv_blocks.device != device:
            self.kv_blocks = self.kv_blocks.to(device)
        return self


def write_kv_to_cache(
    external: ExternalKVBlocks,
    kv_caches: list[torch.Tensor],
) -> None:
    """
    Write precomputed KV tensors into vLLM's paged KV cache.

    Parameters
    ----------
    external : ExternalKVBlocks
        The payload to write.  Must have .target_block_ids set to the
        block IDs allocated by the scheduler.
    kv_caches : list[Tensor]
        self.kv_caches from GPUModelRunnerV1.
        kv_caches[layer_i] shape: [2, total_blocks, block_size, num_kv_heads, head_size]

    After this call external.consumed is set to True.
    """
    if external.consumed:
        return

    num_layers = external.kv_blocks.shape[0]
    target_ids = external.target_block_ids
    num_blocks = len(target_ids)

    assert num_layers == len(kv_caches), (
        f"Layer count mismatch: external has {num_layers} layers "
        f"but kv_caches has {len(kv_caches)}"
    )
    assert external.kv_blocks.shape[2] == num_blocks, (
        f"Block count mismatch: kv_blocks dim2={external.kv_blocks.shape[2]} "
        f"but target_block_ids has {num_blocks} entries"
    )

    # Move to the same device as the KV cache if needed.
    kv_device = kv_caches[0].device
    if external.kv_blocks.device != kv_device:
        external.kv_blocks = external.kv_blocks.to(kv_device)

    for layer_idx in range(num_layers):
        cache = kv_caches[layer_idx]
        # cache shape: [2, total_num_blocks, block_size, num_kv_heads, head_size]
        for blk_pos, blk_id in enumerate(target_ids):
            # external.kv_blocks[layer_idx, :, blk_pos, :, :, :]
            # shape: [2, block_size, num_kv_heads, head_size]
            cache[:, blk_id, :, :, :] = external.kv_blocks[layer_idx, :, blk_pos, :, :, :]

    external.consumed = True


def copy_kv_blocks_in_cache(
    src_block_ids: list[int],
    dst_block_ids: list[int],
    kv_caches: list[torch.Tensor],
) -> None:
    """GPU→GPU block copy within the paged KV cache.

    Copies KV data from src_block_ids into dst_block_ids for every layer.
    Both lists must be the same length; at most min(len(src), len(dst)) blocks
    are copied if they differ.  All operations stay on the GPU (no CPU round-trip).

    Used by Level 4 online KV computation: after D' prefill completes inside
    the same vLLM engine, its blocks are remapped into the main request's
    pre-reserved PAD slots via this call.
    """
    n = min(len(src_block_ids), len(dst_block_ids))
    if n == 0:
        return
    # Minimal binary layer gate: skip D' copy for layers < SKIPPAD_LAYER_INJECT_START
    # (gated layers keep their pre-existing PAD fill, e.g. D-mean).
    import os
    _layer_start = int(os.environ.get("SKIPPAD_LAYER_INJECT_START", "0"))
    for li, cache in enumerate(kv_caches):
        if li < _layer_start:
            continue
        # cache shape: [2, total_blocks, block_size, num_kv_heads, head_size]
        src = torch.tensor(src_block_ids[:n], device=cache.device)
        dst = torch.tensor(dst_block_ids[:n], device=cache.device)
        cache[:, dst, :, :, :] = cache[:, src, :, :, :]


def copy_kv_slots_in_cache(
    src_slot_ids: list[int],
    dst_slot_ids: list[int],
    kv_caches: list[torch.Tensor],
) -> None:
    """Token-granularity KV copy within the paged KV cache.

    Used by Q re-prefill: after Q_reprefill computes Q's KV with [D + D' + Q]
    context, copies Q's slot KVs into the main request's Q token positions.

    Unlike copy_kv_blocks_in_cache (block granularity), this operates at
    individual token (slot) level so Q start doesn't need to be block-aligned.

    Parameters
    ----------
    src_slot_ids : list[int]
        Physical slot IDs (block_id * block_size + offset) for each Q token
        in the Q_reprefill request.
    dst_slot_ids : list[int]
        Physical slot IDs for the corresponding Q token positions in the
        main (SkipPAD) request.
    kv_caches : list[Tensor]
        vLLM's KV cache tensors, each of shape
        [2, total_num_blocks, block_size, num_kv_heads, head_size].
    """
    if not src_slot_ids or not dst_slot_ids:
        return
    n = min(len(src_slot_ids), len(dst_slot_ids))
    for cache in kv_caches:
        bs = cache.shape[2]  # block_size is dim 2
        src = torch.tensor(src_slot_ids[:n], dtype=torch.long,
                           device=cache.device)
        dst = torch.tensor(dst_slot_ids[:n], dtype=torch.long,
                           device=cache.device)
        # Advanced indexing: cache[kv, block_id, offset, head, dim]
        # src//bs and src%bs are 1-D tensors of length n; PyTorch pairs them
        # element-wise → selects n (block_id, offset) pairs simultaneously.
        cache[:, dst // bs, dst % bs, :, :] = cache[:, src // bs, src % bs, :, :]


def build_external_kv_blocks(
    kv_blocks_tensor: torch.Tensor,
    target_block_ids: list[int],
    num_tokens: int,
) -> ExternalKVBlocks:
    """
    Convenience constructor for tests and pipeline code.

    Parameters
    ----------
    kv_blocks_tensor : Tensor
        [num_layers, 2, num_blocks, block_size, num_kv_heads, head_size]
    target_block_ids : list[int]
        Pre-allocated block IDs in vLLM's KV cache.
    num_tokens : int
        Real tokens encoded in this KV (may be < num_blocks * block_size).
    """
    return ExternalKVBlocks(
        kv_blocks=kv_blocks_tensor,
        target_block_ids=target_block_ids,
        num_tokens=num_tokens,
    )
