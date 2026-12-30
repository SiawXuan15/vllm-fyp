# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Model of PyTorch's CUDA caching allocator for one E1 MLP call.

Predicts the incremental ``max_memory_allocated`` peak of the reference MLP
and of the op body (``LlamaMLP._forward`` / ``hybrid_prefill_forward``) by
replaying their allocation sequence under the allocator's rules, so that
measured peaks can be compared exactly. The theoretical formula in
validate-e1-mlp.py (``predicted_peaks``) models only 512-byte rounding and is
kept unchanged as the tensor-bytes prediction.

Rules, from PyTorch 2.14.0 (build commit 08187d9e0fba026dc8217405802ab5381dc88d90,
identical to tag v2.14.0 for these files):

* c10/core/AllocatorConfig.h:16-25: kSmallBuffer 2 MiB, kMinBlockSize 512,
  kSmallSize 1 MiB, kMinLargeAlloc 10 MiB, kRoundLarge 2 MiB; :339 default
  large_segment_size 20 MiB; :341 max_split_size unlimited; :352 expandable
  segments off.
* c10/cuda/CUDACachingAllocator.cpp:3060-3072 round_size (512 bytes without
  roundup_power2_divisions); :3675-3693 should_split (small pool or expandable
  segments: remaining >= 512; large pool: remaining > 1 MiB); :3695-3703
  get_allocation_size (<= 1 MiB: 2 MiB; < 10 MiB: 20 MiB; else 2 MiB multiple);
  :3714 best fit (smallest block of sufficient size); :2162 allocated bytes
  count the block's size after the split decision.

Assumptions (not modelled): one stream; no roundup_power2_divisions,
max_split_size or garbage collection; free cached blocks at the start of a
call are given explicitly (``free_blocks``), else none.
"""

import math
from dataclasses import dataclass, field

K_MIN_BLOCK = 512
K_SMALL_SIZE = 1 << 20
K_SMALL_BUFFER = 2 << 20
K_MIN_LARGE_ALLOC = 10 << 20
K_ROUND_LARGE = 2 << 20
LARGE_SEGMENT = 20 << 20
TORCH_VERSION = "2.14.0"
TORCH_COMMIT = "08187d9e0fba026dc8217405802ab5381dc88d90"


def round_size(nbytes: int) -> int:
    return max(K_MIN_BLOCK, -(-nbytes // K_MIN_BLOCK) * K_MIN_BLOCK)


def segment_size(size: int) -> int:
    if size <= K_SMALL_SIZE:
        return K_SMALL_BUFFER
    if size < K_MIN_LARGE_ALLOC:
        return LARGE_SEGMENT
    return K_ROUND_LARGE * -(-size // K_ROUND_LARGE)


@dataclass
class Block:
    segment: int
    offset: int
    size: int
    small: bool
    free: bool = True
    request: int = 0


@dataclass
class CachingAllocator:
    expandable_segments: bool = False
    blocks: list = field(default_factory=list)
    segments: int = 0
    allocated: int = 0
    peak: int = 0
    peak_live: list = field(default_factory=list)

    def seed_free_block(self, size: int, small: bool) -> None:
        """A free cached block that exists before the call (own segment)."""
        self.blocks.append(Block(self.segments, 0, size, small))
        self.segments += 1

    def malloc(self, nbytes: int) -> Block:
        size = round_size(nbytes)
        small = size <= K_SMALL_SIZE
        fits = [
            b for b in self.blocks if b.free and b.small == small and b.size >= size
        ]
        if fits:
            block = min(fits, key=lambda b: (b.size, b.segment, b.offset))
        else:
            seg = size if self.expandable_segments else segment_size(size)
            block = Block(self.segments, 0, seg, small)
            self.segments += 1
            self.blocks.append(block)
        remaining = block.size - size
        if small or self.expandable_segments:
            split = remaining >= K_MIN_BLOCK
        else:
            split = remaining > K_SMALL_SIZE
        if split:
            self.blocks.append(
                Block(block.segment, block.offset + size, remaining, small)
            )
            block.size = size
        block.free = False
        block.request = size
        self.allocated += block.size
        if self.allocated > self.peak:
            self.peak = self.allocated
            self.peak_live = [b for b in self.blocks if not b.free]
            self.peak_live = [(b.request, b.size) for b in self.peak_live]
        return block

    def free(self, block: Block) -> None:
        block.free = True
        self.allocated -= block.size
        same = sorted(
            (b for b in self.blocks if b.segment == block.segment),
            key=lambda b: b.offset,
        )
        kept = []
        for b in same:
            if kept and kept[-1].free and b.free:
                kept[-1].size += b.size
                self.blocks.remove(b)
            else:
                kept.append(b)


def balanced_bounds(rows: int, max_chunk: int) -> list[tuple[int, int]]:
    """As llama.hybrid_prefill_chunk_bounds: ceil(n / C) near-equal chunks."""
    if max_chunk <= 0 or rows <= max_chunk:
        return [(0, rows)]
    k = math.ceil(rows / max_chunk)
    q, r = divmod(rows, k)
    out, start = [], 0
    for i in range(k):
        end = start + q + (1 if i < r else 0)
        out.append((start, end))
        start = end
    return out


def fixed_bounds(rows: int, chunk: int) -> list[tuple[int, int]]:
    """The eager prototype's fixed chunks of C rows."""
    if chunk <= 0 or rows <= chunk:
        return [(0, rows)]
    return [(s, min(s + chunk, rows)) for s in range(0, rows, chunk)]


def _mlp(a: CachingAllocator, rows, hidden, intermediate, elem) -> Block:
    """LlamaMLP._forward: gate_up, act, gate_up freed, down, act freed."""
    gate_up = a.malloc(rows * 2 * intermediate * elem)
    act = a.malloc(rows * intermediate * elem)
    a.free(gate_up)
    down = a.malloc(rows * hidden * elem)
    a.free(act)
    return down


def predict_peak(
    rows: int,
    hidden: int,
    intermediate: int,
    bounds: list[tuple[int, int]],
    elem: int = 2,
    expandable_segments: bool = False,
    free_blocks: list[tuple[int, bool]] = (),
) -> dict:
    """Incremental peak of one call (input excluded; output kept, as measured).

    One chunk is the reference path; several chunks preallocate the output
    and free each chunk's result after copying it in (hybrid_prefill_forward).
    """
    a = CachingAllocator(expandable_segments=expandable_segments)
    for size, small in free_blocks:
        a.seed_free_block(size, small)
    if len(bounds) == 1:
        _mlp(a, rows, hidden, intermediate, elem)
    else:
        a.malloc(rows * hidden * elem)
        for start, end in bounds:
            a.free(_mlp(a, end - start, hidden, intermediate, elem))
    large_live = [(r, s) for r, s in a.peak_live if r > K_SMALL_SIZE]
    return dict(
        peak=a.peak,
        live_at_peak=a.peak_live,
        slack_at_peak=sum(s - r for r, s in a.peak_live),
        large_live_at_peak=len(large_live),
        split_slack_bound=len(large_live) * K_SMALL_SIZE,
    )
