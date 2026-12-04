# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Block-table fork and refcounts for engine beam search."""

import random

import pytest
import torch

from tests.v1.core.utils import new_kv_cache_group
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.single_type_kv_cache_manager import (
    CrossAttentionManager,
    FullAttentionManager,
)
from vllm.v1.kv_cache_interface import AttentionSpec

pytestmark = pytest.mark.cpu_test


def _pool_and_manager(cls, num_gpu_blocks=48, block_size=4):
    spec = AttentionSpec(
        block_size=block_size,
        num_kv_heads=1,
        head_size=1,
        dtype=torch.float32,
    )
    pool = BlockPool(
        num_gpu_blocks=num_gpu_blocks,
        enable_caching=False,
        hash_block_size=block_size,
    )
    group = new_kv_cache_group(["layer"], spec, manager_config=cls.config())
    manager = cls(
        group,
        block_pool=pool,
        enable_caching=False,
        kv_cache_group_id=0,
        scheduler_block_size=block_size,
    )
    # The null block is taken out of the free queue at pool init.
    assert pool.get_num_free_blocks() == num_gpu_blocks - 1
    return pool, manager


def _release_copies(pool, manager):
    for source, copied in manager.take_pending_cow_copies():
        pool.free_blocks([source, copied])


def test_fork_shares_full_blocks_and_copies_the_partial_tail():
    pool, manager = _pool_and_manager(FullAttentionManager)
    num_tokens = 10  # two full blocks and a 2-token tail
    manager.allocate_new_blocks(
        "src", num_tokens=num_tokens, num_tokens_main_model=num_tokens
    )
    src = list(manager.req_to_blocks["src"])
    src_refs = [block.ref_cnt for block in src]

    manager.fork_block_table("src", "dst", num_tokens)
    dst = manager.req_to_blocks["dst"]

    assert dst[0] is src[0] and dst[1] is src[1]
    assert src[0].ref_cnt == src_refs[0] + 1
    assert src[1].ref_cnt == src_refs[1] + 1
    assert dst[2] is not src[2]
    assert src[2].ref_cnt == src_refs[2] + 1
    assert dst[2].ref_cnt == 2

    copies = manager.take_pending_cow_copies()
    assert len(copies) == 1
    assert copies[0] == (src[2], dst[2])
    pool.free_blocks([src[2], dst[2]])
    assert src[2].ref_cnt == src_refs[2]
    assert dst[2].ref_cnt == 1

    manager.free("dst")
    assert src[0].ref_cnt == src_refs[0]
    assert dst[2].ref_cnt == 0
    manager.free("src")
    assert pool.get_num_free_blocks() == 47


def test_aligned_fork_does_not_copy():
    pool, manager = _pool_and_manager(FullAttentionManager)
    manager.allocate_new_blocks("src", num_tokens=8, num_tokens_main_model=8)
    src = list(manager.req_to_blocks["src"])
    manager.fork_block_table("src", "dst", 8)
    assert manager.req_to_blocks["dst"] == src
    assert manager.take_pending_cow_copies() == []
    assert all(block.ref_cnt == 2 for block in src)
    manager.free("dst")
    manager.free("src")
    assert pool.get_num_free_blocks() == 47


def test_cross_attention_table_is_shared_not_copied():
    pool, manager = _pool_and_manager(CrossAttentionManager)
    manager.allocate_new_blocks("src", num_tokens=10, num_tokens_main_model=10)
    src = list(manager.req_to_blocks["src"])
    manager.share_block_table("src", "dst")
    assert manager.req_to_blocks["dst"] == src
    assert manager.req_to_blocks["dst"] is not manager.req_to_blocks["src"]
    assert all(block.ref_cnt == 2 for block in src)
    assert manager.take_pending_cow_copies() == []
    manager.free("src")
    assert all(block.ref_cnt == 1 for block in src)
    manager.free("dst")
    assert pool.get_num_free_blocks() == 47


def test_move_then_fork_does_not_chain_a_copy():
    pool, manager = _pool_and_manager(FullAttentionManager)
    manager.allocate_new_blocks("src", num_tokens=10, num_tokens_main_model=10)
    moved = list(manager.req_to_blocks["src"])
    manager.move_request_blocks("src", "src#hold")
    assert "src" not in manager.req_to_blocks
    manager.fork_block_table("src#hold", "dst", 10)
    copies = manager.take_pending_cow_copies()
    assert len(copies) == 1
    source, copied = copies[0]
    assert source is moved[2]
    assert copied is manager.req_to_blocks["dst"][2]
    assert copied is not source
    # Full blocks are shared, not copied, so the copy dest is not a source.
    assert copied not in moved
    pool.free_blocks([source, copied])
    manager.free("dst")
    manager.free("src#hold")
    assert pool.get_num_free_blocks() == 47


def test_fork_onto_an_existing_dest_frees_the_old_table():
    pool, manager = _pool_and_manager(FullAttentionManager)
    manager.allocate_new_blocks("src", num_tokens=8, num_tokens_main_model=8)
    manager.allocate_new_blocks("dst", num_tokens=4, num_tokens_main_model=4)
    old_dst = list(manager.req_to_blocks["dst"])
    manager.fork_block_table("src", "dst", 8)
    assert all(block.ref_cnt == 0 for block in old_dst)
    assert manager.req_to_blocks["dst"] == manager.req_to_blocks["src"]
    manager.free("dst")
    manager.free("src")
    assert pool.get_num_free_blocks() == 47


def test_fork_raises_before_touching_blocks_when_the_pool_is_empty():
    pool, manager = _pool_and_manager(FullAttentionManager, num_gpu_blocks=4)
    manager.allocate_new_blocks("src", num_tokens=9, num_tokens_main_model=9)
    assert pool.get_num_free_blocks() == 0
    src = list(manager.req_to_blocks["src"])
    refs = [block.ref_cnt for block in src]
    with pytest.raises(ValueError, match="free blocks"):
        manager.fork_block_table("src", "dst", 9)
    assert "dst" not in manager.req_to_blocks
    assert [block.ref_cnt for block in src] == refs
    assert pool.get_num_free_blocks() == 0


def test_aligned_fork_needs_no_new_block_and_cross_attention_never_does():
    _pool, full = _pool_and_manager(FullAttentionManager)
    full.allocate_new_blocks("src", num_tokens=8, num_tokens_main_model=8)
    assert full.copies_for_fork("src", 8) == 0
    assert full.copies_for_fork("src", 7) == 1
    _pool, cross = _pool_and_manager(CrossAttentionManager)
    cross.allocate_new_blocks("src", num_tokens=10, num_tokens_main_model=10)
    assert cross.copies_for_fork("src", 10) == 0


def test_random_forks_return_every_block():
    pool, manager = _pool_and_manager(FullAttentionManager, num_gpu_blocks=64)
    rng = random.Random(1)
    live: list[str] = []
    for i in range(40):
        roll = rng.random()
        if not live or (roll < 0.5 and pool.get_num_free_blocks() > 8):
            req_id = f"r{i}"
            tokens = rng.choice([4, 7, 8, 11, 16])
            try:
                manager.allocate_new_blocks(
                    req_id, num_tokens=tokens, num_tokens_main_model=tokens
                )
            except ValueError:
                continue
            live.append(req_id)
        elif roll < 0.8:
            src = rng.choice(live)
            dst = f"f{i}"
            tokens = len(manager.req_to_blocks[src]) * 4
            if rng.random() < 0.5:
                tokens -= 1
            manager.fork_block_table(src, dst, max(tokens, 1))
            live.append(dst)
            _release_copies(pool, manager)
        else:
            victim = live.pop(rng.randrange(len(live)))
            manager.free(victim)
            _release_copies(pool, manager)
    for req_id in live:
        manager.free(req_id)
    _release_copies(pool, manager)
    assert pool.get_num_free_blocks() == 63
