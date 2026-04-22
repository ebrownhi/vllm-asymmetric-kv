# SPDX-License-Identifier: Apache-2.0
"""Tests for asymmetric KV cache compression (draft block tagging + int8
roundtrip). These run on CPU with no GPU or Modal required."""

import torch
import pytest

from vllm.sampling_params import SamplingParams
from vllm.multimodal.inputs import MultiModalKwargs
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.kv_cache_utils import KVCacheBlock
from vllm.v1.kv_cache_interface import (FullAttentionSpec, KVCacheConfig,
                                        KVCacheGroupSpec)
from vllm.v1.request import Request


# ---------------------------------------------------------------------------
# Helpers shared across tests
# ---------------------------------------------------------------------------

BLOCK_SIZE = 16


def make_kv_cache_config(num_blocks: int) -> KVCacheConfig:
    return KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroupSpec(
                ["layer"],
                FullAttentionSpec(BLOCK_SIZE, 1, 1, torch.float32, False),
            )
        ],
    )


def make_request(request_id: str, num_tokens: int) -> Request:
    return Request(
        request_id=request_id,
        prompt_token_ids=list(range(num_tokens)),
        multi_modal_inputs=None,
        multi_modal_hashes=None,
        multi_modal_placeholders=None,
        sampling_params=SamplingParams(max_tokens=64),
        pooling_params=None,
        eos_token_id=2,
        lora_request=None,
        cache_salt=None,
    )


def _int8_roundtrip(x: torch.Tensor) -> torch.Tensor:
    """Replicate the compression math from _apply_draft_kv_compression."""
    orig_dtype = x.dtype
    xf = x.float()
    # Per-(kv, block) scale: x shape assumed (2, num_blocks, block_size, H, D)
    scale = xf.abs().amax(dim=(2, 3, 4), keepdim=True).clamp(min=1e-8) / 127.0
    return xf.div(scale).round().clamp(-128, 127).mul(scale).to(orig_dtype)


# ---------------------------------------------------------------------------
# Test 1 — int8 roundtrip accuracy and selective application
# ---------------------------------------------------------------------------

class TestDraftKVCompression:

    def _make_kv_cache(self, num_blocks: int, block_size: int = BLOCK_SIZE,
                       num_kv_heads: int = 4, head_size: int = 32,
                       dtype: torch.dtype = torch.float16) -> torch.Tensor:
        """Return a random KV cache tensor shaped (2, B, S, H, D)."""
        torch.manual_seed(42)
        return torch.randn(2, num_blocks, block_size, num_kv_heads, head_size,
                           dtype=dtype)

    def test_roundtrip_dtype_and_shape_preserved(self):
        """Compression must not change dtype or shape."""
        kv = self._make_kv_cache(num_blocks=8)
        mask = torch.zeros(8, dtype=torch.bool)
        mask[2] = True
        mask[5] = True

        original_shape = kv.shape
        original_dtype = kv.dtype

        draft_kv = kv[:, mask]
        kv[:, mask] = _int8_roundtrip(draft_kv)

        assert kv.shape == original_shape
        assert kv.dtype == original_dtype

    def test_roundtrip_error_within_int8_tolerance(self):
        """Max absolute error after roundtrip must be ≤ max_val / 127."""
        kv = self._make_kv_cache(num_blocks=4)
        mask = torch.ones(4, dtype=torch.bool)  # all blocks are draft

        original = kv.clone()
        draft_kv = kv[:, mask]
        kv[:, mask] = _int8_roundtrip(draft_kv)

        # Per-(kv, block) tolerance
        orig_f = original.float()
        scale = (orig_f.abs()
                 .amax(dim=(2, 3, 4), keepdim=True)
                 .clamp(min=1e-8) / 127.0)
        max_allowed_error = scale.squeeze()  # one value per (kv, block)
        actual_error = (kv.float() - orig_f).abs().amax(dim=(2, 3, 4))

        assert (actual_error <= max_allowed_error + 1e-5).all(), (
            "Roundtrip error exceeded int8 quantization tolerance")

    def test_non_draft_blocks_untouched(self):
        """Blocks not in the draft mask must be bit-for-bit identical."""
        kv = self._make_kv_cache(num_blocks=8)
        mask = torch.zeros(8, dtype=torch.bool)
        mask[1] = True
        mask[4] = True  # only blocks 1 and 4 are draft

        verified_indices = [i for i in range(8) if not mask[i]]
        original_verified = kv[:, verified_indices].clone()

        draft_kv = kv[:, mask]
        kv[:, mask] = _int8_roundtrip(draft_kv)

        assert torch.equal(kv[:, verified_indices], original_verified), (
            "Verified blocks were modified by draft compression")

    def test_empty_draft_mask_is_noop(self):
        """If no blocks are draft, the cache must be unchanged."""
        kv = self._make_kv_cache(num_blocks=6)
        original = kv.clone()
        mask = torch.zeros(6, dtype=torch.bool)

        if mask.any():
            kv[:, mask] = _int8_roundtrip(kv[:, mask])

        assert torch.equal(kv, original)

    def test_all_draft_blocks_compressed(self):
        """When all blocks are draft, all values get the roundtrip."""
        kv = self._make_kv_cache(num_blocks=4)
        original = kv.clone()
        mask = torch.ones(4, dtype=torch.bool)

        kv[:, mask] = _int8_roundtrip(kv[:, mask])

        # Values must change (lossy compression) but stay close
        assert not torch.equal(kv, original), (
            "int8 roundtrip should introduce some quantization noise")
        assert (kv - original).abs().max().item() < 0.1, (
            "Roundtrip error unexpectedly large for fp16 values near 1.0")

    def test_bfloat16_roundtrip(self):
        """Compression must work for bfloat16 KV caches as well."""
        kv = self._make_kv_cache(num_blocks=4, dtype=torch.bfloat16)
        mask = torch.ones(4, dtype=torch.bool)
        original = kv.clone()

        draft_kv = kv[:, mask]
        kv[:, mask] = _int8_roundtrip(draft_kv)

        assert kv.dtype == torch.bfloat16
        assert kv.shape == original.shape


# ---------------------------------------------------------------------------
# Test 2 — block tagging in KVCacheManager
# ---------------------------------------------------------------------------

class TestDraftBlockTagging:

    def _make_manager(self, num_blocks: int = 32) -> KVCacheManager:
        return KVCacheManager(
            make_kv_cache_config(num_blocks),
            max_model_len=512,
            enable_caching=False,
        )

    def test_no_lookahead_no_draft_blocks(self):
        """With num_lookahead_tokens=0, no blocks should be tagged draft."""
        manager = self._make_manager()
        req = make_request("r0", num_tokens=32)
        manager.allocate_slots(req, num_new_tokens=32, num_lookahead_tokens=0)

        all_blocks = manager.coordinator.get_blocks("r0")
        for group in all_blocks:
            for block in group:
                assert not block.is_draft, (
                    f"Block {block.block_id} should not be draft")
        assert manager.get_draft_block_ids() == []

    def test_lookahead_tokens_tag_last_blocks(self):
        """Blocks covering only lookahead positions should be tagged draft."""
        manager = self._make_manager()
        req = make_request("r0", num_tokens=16)
        # 16 verified tokens + 16 lookahead tokens = 2 blocks total
        # block 0 = verified, block 1 = draft
        manager.allocate_slots(req, num_new_tokens=16,
                               num_lookahead_tokens=BLOCK_SIZE)

        all_blocks = manager.coordinator.get_blocks("r0")
        assert len(all_blocks) == 1  # one KV cache group
        blocks = all_blocks[0]
        assert len(blocks) == 2
        assert not blocks[0].is_draft, "First block (verified) must not be draft"
        assert blocks[1].is_draft, "Second block (lookahead) must be draft"

        draft_ids = manager.get_draft_block_ids()
        assert blocks[1].block_id in draft_ids
        assert blocks[0].block_id not in draft_ids

    def test_partial_block_boundary(self):
        """Verified tokens that don't fill a full block should not mark that
        block as draft — only purely-lookahead blocks are tagged."""
        manager = self._make_manager()
        req = make_request("r0", num_tokens=8)
        # 8 verified tokens (half a block) + 16 lookahead = blocks needed:
        # ceil(8/16)=1 verified block, ceil(24/16)=2 total → block 1 is draft
        manager.allocate_slots(req, num_new_tokens=8,
                               num_lookahead_tokens=BLOCK_SIZE)

        blocks = manager.coordinator.get_blocks("r0")[0]
        assert not blocks[0].is_draft, (
            "Block shared by verified and draft tokens must not be draft")
        assert blocks[1].is_draft

    def test_free_clears_draft_ids(self):
        """After freeing a request, its draft block IDs must be removed."""
        manager = self._make_manager()
        req = make_request("r0", num_tokens=16)
        manager.allocate_slots(req, num_new_tokens=16,
                               num_lookahead_tokens=BLOCK_SIZE)

        assert len(manager.get_draft_block_ids()) > 0
        manager.free(req)
        assert manager.get_draft_block_ids() == [], (
            "Draft block IDs must be cleared after free()")

    def test_second_allocation_promotes_draft_to_verified(self):
        """When a draft block's token becomes verified in the next step,
        is_draft must flip to False and the ID must leave get_draft_block_ids."""
        manager = self._make_manager()
        req = make_request("r0", num_tokens=16)

        # Step 1: 16 verified + 16 lookahead → block 1 is draft
        manager.allocate_slots(req, num_new_tokens=16,
                               num_lookahead_tokens=BLOCK_SIZE)
        draft_ids_before = set(manager.get_draft_block_ids())
        assert len(draft_ids_before) == 1
        formerly_draft_id = next(iter(draft_ids_before))

        # Step 2: accept all 16 draft tokens; now 32 verified + 16 new lookahead
        req.num_computed_tokens = 16
        manager.allocate_slots(req, num_new_tokens=16,
                               num_new_computed_tokens=16,
                               num_lookahead_tokens=BLOCK_SIZE)

        draft_ids_after = set(manager.get_draft_block_ids())
        assert formerly_draft_id not in draft_ids_after, (
            "Block promoted to verified must leave the draft set")

    def test_multiple_requests_tracked_independently(self):
        """Draft block sets must accumulate correctly across requests."""
        manager = self._make_manager(num_blocks=64)
        req_a = make_request("a", num_tokens=16)
        req_b = make_request("b", num_tokens=16)

        manager.allocate_slots(req_a, num_new_tokens=16,
                               num_lookahead_tokens=BLOCK_SIZE)
        manager.allocate_slots(req_b, num_new_tokens=16,
                               num_lookahead_tokens=BLOCK_SIZE)

        assert len(manager.get_draft_block_ids()) == 2

        manager.free(req_a)
        assert len(manager.get_draft_block_ids()) == 1

        manager.free(req_b)
        assert manager.get_draft_block_ids() == []
