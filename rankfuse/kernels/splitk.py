"""The split-K engine: the two Triton kernels that RF1 and every RF2 variant launch.

It registers nothing itself. Its public pieces, from the top of a call down:

    check_call   check one call's inputs, allocate out, find the batch's maximum rank and width
    launch       run the kernels over some rows at one width: with its switches off, "generic
                 RF1" (rf1_fused on the whole batch, rf2_ranges on each bucket's rows)
    splitk_pass  the two kernel launches for one group of tokens (rf2_bucketed calls it directly)

The variant files (rankfuse_rf1.py, rankfuse_rf2_*.py) each own their wrapper and whichever
switches they need; they differ only in which tokens a block reads and how wide it runs
(section 4).

=====================================================================================
1. What this operator computes
=====================================================================================

For every token t with rank r_t (rankfuse/interface.py):

    y[t] = scale(r_t) * x[t] @ A_t[:r_t].T @ B[:r_t]

    x           [T, h_in]       one row per token (requests are already flattened)
    A_t         [r_max, h_in]   A transposed: the rank-r prefix is rows [:r], contiguous
    B           [r_max, h_out]  the rank-r prefix is rows [:r], contiguous
    token_ranks [T]             rank of each token; 0 means "no adapter", so y[t] = 0
    y           [T, h_out]      the LoRA delta (or out += delta with add=True)

The shrink is v = x @ A_t.T (h_in -> r numbers per token); the expand is y = v @ B (r -> h_out).
Computing v for more rank columns than a token needs and zeroing the extras (the rank mask)
gives the same y, so one matmul at the batch's width serves every rank in the batch.

=====================================================================================
2. The two kernels
=====================================================================================

    _splitk_shrink_kernel  grid (m_tiles, S, n_slices). Program (m, k, s) reduces slice k of
        h_in (K_PER inputs, a whole number of BH chunks) for token block m over R rank rows,
        and stores its partial v [BM, R] in fp32 to the workspace ws[s, k, tok, :]. Splitting
        h_in across S programs that run at once shortens the chain of dependent loads from
        h_in / BH steps to K_PER / BH (cuBLAS splits a skinny matmul the same way). Without the
        split, decode-sized batches run about one program per SM, each waiting on its loads.
    _splitk_expand_kernel  sums the S partials of its tokens, applies the rank mask and the
        per-rank scale (both act per token, so they commute with the sum), casts v to the
        output dtype and multiplies by B[:R], writing out or adding into it (add=True). Two
        layouts:
          LOOP      grid (m_tiles, n_split, n_slices): each program walks a strip of columns
                    in BN-wide tiles; n_split aims at EXPAND_WAVES programs per SM.
          not LOOP  grid (m_tiles, cdiv(h_out, BN), n_slices): each program writes one BM x BN
                    tile with no loop, which keeps many output writes in flight on long prompts
                    (a loop that ran once still cost ~30% there).

    ws          [n_slices, S, T, R_PAD] fp32, allocated per call (inside a CUDA-graph capture
                it comes from the graph's pool). At T = 32 with S = 16 it is 128 KiB and stays
                in L2, so the partials rarely reach HBM.
    ALIGNED     when every slice width (hence every offset) is a multiple of 16, the expand is
                told so with tl.multiple_of and the output stores are vectorized. The offsets come
                from a table in memory, so the compiler cannot infer this (8192-token expand:
                67 -> 45 us on an H200).
    Rank 0      needs no special case at a fixed width: its v is masked to zero.

HBM traffic is x and A_t[:R], B[:R] read once and out written (and read with add=True);
repeated reads of x and the weights by other programs are usually served from L2.

=====================================================================================
3. Launch settings
=====================================================================================

Chosen on the host for each launch, from the width R it runs at and its token count:

    _config      block size, warps, BH, stages, tiled-expand BN and LOOP vs not. Default rules
                 below, overridden per (width, token range) by tuned_a100.py on the GPU it was
                 tuned on (RANKFUSE_TUNED=0 turns that off). TOKEN_RANGES gives the ranges.
    _block_m     default tokens per program: 16 up to 128 tokens, else 64 / 32 / 16 by width so v
                 fits in registers.
    _split_count S, enough shrink programs to cover the SMs about SPLITK_WAVES times (1 to
                 MAX_SPLIT_K, at least MIN_SPLIT_K_TILED above EXPAND_TILED_MIN_TOKENS).
    _splitk_shrink_tiles  lowers the pipeline depth, then BH, when the x and A_t tiles would not
                 fit in shared memory (fp32, r_max 128-256, smaller GPUs).

The default constants were picked on an H200 (4096 x 4096, r_max 64): best geometric-mean GPU
time against B1 over T = 1..8192 in a graph-replay sweep.

=====================================================================================
4. How the RF2 variants reuse the kernels
=====================================================================================

Every variant ends in splitk_pass, so slices, the alignment hint and the tile rules are the same
for all of them. They differ in which tokens a block reads and how wide it runs:

    rf1_fused     launch, whole batch, the batch's width                       (rankfuse_rf1.py)
    rf2_ranges    launch per bucket on that bucket's contiguous rows of a
                  rank-sorted batch, at the bucket's width and settings        (rankfuse_rf2_ranges.py)
    rf2_bucketed  splitk_pass per bucket at its width, tokens read through
                  that bucket's index (INDEXED)                                (rankfuse_rf2_bucketed.py)
    rf2_segment   launch with rank_skip: each block reads its tokens' ranks
                  and branches to a part compiled for its own bucket
                  (16/32/64/128/256), over the batch order                     (rankfuse_rf2_segment.py)
    rf2_index     launch with rank_skip and index: the same over a
                  rank-sorted index list                                       (rankfuse_rf2_index.py)

Controls: force_rank = r_limit (rf2_segment_fw, rf2_index_fw) makes every block take the batch's
bucket through the same binary, so segment vs segment_fw is the effect of skipping alone.
rank_probe 1 / 2 (rf2_probe_read, rf2_probe_branch, in rankfuse_rf2_segment.py) add only the rank
read, or the read and one branch, at RF1's width, to measure what that costs.

=====================================================================================
5. Call options (check_call, and every variant's raw-tensor function)
=====================================================================================

    add=True        out += delta in the same pass, instead of a separate add over [T, h_out].
    slice_sizes     A_t [S, r_max, h_in] and B [S, r_max, n_max] hold S adapters that share x
                    and write consecutive column ranges of out (vLLM's fused q/k/v and gate/up).
                    Slice s writes slice_sizes[s] columns starting at sum(slice_sizes[:s]); B[s]
                    rows are padded to n_max. Every slice runs in the same launch.
    out             may be a column view of a larger buffer: only out.stride(1) == 1 is needed.
    r_limit         batch maximum rank. Leave it None in benchmarks so the call pays the same one
                    host sync as B1; a serving engine passes it, which removes every host sync.
    scale_table     [r_max + 1] fp32 per-rank scale, or None.
    split_k         (rf1) None (default): S from _split_count; n >= 1: about n slices.
    order           (rf2_index) a rank-sorted order built once per step and reused across layers;
                    default torch.argsort.
    full_width      (rf2_segment, rf2_index) the control above.

CUDA graphs: with r_limit passed, a call makes no host syncs and allocates only `out` (when not
given), the workspace and rf2_index's sort. Call it once before capture so the kernels
compile and the cached scale and slice tables exist; capture and replay then work.

=====================================================================================
6. Assumptions
=====================================================================================

* One adapter per call (per slice); every token reads the same A_t and B.
* x, A_t, B contiguous and sharing one dtype (fp16, bf16, fp32) with out; token_ranks
  int32/int64.
* Every token rank is <= r_limit. When the caller passes r_limit this is trusted, not checked.
  A larger rank is silently truncated to r_limit at a fixed width; with rank_skip a block whose
  maximum rank is above the width matches no bucket and writes nothing, so its rows keep whatever
  out held.
* Offsets are int32, so T * h and r_max * h must stay below 2**31.
* Only block sizes, widths (R, R_PAD) and feature flags (HAS_SCALE, ADD_OUT, ALIGNED, LOOP,
  INDEXED, RANK_SKIP, RANK_PROBE) are compile-time constants; T, h_in, n_max, r_limit,
  force_rank and cols_per_prog are runtime arguments, so a new batch size does not recompile.
"""

import functools
import os
from dataclasses import dataclass

import torch
import triton
import triton.language as tl

from rankfuse.interface import MatryoshkaLoRA
from rankfuse.kernels._common import SUPPORTED_DTYPES

MAX_R_PAD = 256

# Default launch rules (section 3), overridden per width by tuned_a100.py on its GPU.
SPLITK_BLOCK_H = 128  # h_in chunk per shrink step
SPLITK_STAGES = 3  # loads in flight in the shrink loop
SPLITK_WAVES = 1  # shrink programs per SM to aim for when choosing the slice count
MAX_SPLIT_K = 16
EXPAND_BLOCK_N = 128
EXPAND_WAVES = 4  # expand programs per SM to aim for
EXPAND_WARPS = 4
# Above EXPAND_TILED_MIN_TOKENS the expand runs one output tile per program (no column loop),
# with wider tiles and more warps: about 2x faster than the strip layout at 1024-8192 tokens.
EXPAND_TILED_MIN_TOKENS = 128
EXPAND_TILED_BLOCK_N = 256
EXPAND_TILED_WARPS = 8
MIN_SPLIT_K_TILED = 2  # at least this many shrink slices above EXPAND_TILED_MIN_TOKENS
USE_ALIGNED_HINT = True  # bench/rf1_ablation.py turns it off to measure it


@triton.jit
def _splitk_shrink_part(x_ptr, a_s, ws_k, tok, pos, row_ok, H_IN, r_limit, h_lo, K_PER,
                        BM: tl.constexpr, BH: tl.constexpr, R: tl.constexpr, R_PAD: tl.constexpr):
    # Reduce one h_in slice over R rank rows; the partial v goes to the workspace.
    k = tl.arange(0, R)
    k_ok = k < r_limit
    v = tl.zeros((BM, R), dtype=tl.float32)
    for h_start in range(0, K_PER, BH):
        h = h_lo + h_start + tl.arange(0, BH)
        h_ok = h < H_IN
        x = tl.load(x_ptr + tok[:, None] * H_IN + h[None, :], mask=row_ok[:, None] & h_ok[None, :], other=0.0)
        a = tl.load(a_s + k[:, None] * H_IN + h[None, :], mask=k_ok[:, None] & h_ok[None, :], other=0.0)
        v += tl.dot(x, tl.trans(a), input_precision="ieee")
    tl.store(ws_k + pos[:, None] * R_PAD + k[None, :], v, mask=row_ok[:, None])


# force_rank is left out of specialization: rank skipping and its full-width control run the
# same compiled binary, so the rank width taken at run time is their only difference.
@triton.jit(do_not_specialize=["force_rank"])
def _splitk_shrink_kernel(
    x_ptr,
    a_ptr,
    ranks_ptr,
    index_ptr,
    ws_ptr,
    count,
    ws_row0,
    T,
    H_IN,
    r_limit,
    force_rank,
    K_PER,
    A_SLICE,
    WS_SLICE,
    BM: tl.constexpr,
    BH: tl.constexpr,
    R: tl.constexpr,
    R_PAD: tl.constexpr,
    INDEXED: tl.constexpr,
    RANK_SKIP: tl.constexpr,
    RANK_PROBE: tl.constexpr,
):
    # Section 2, the shrink: token block m, h_in slice k, output slice s.
    pid_k = tl.program_id(1)
    pid_s = tl.program_id(2)
    pos = tl.program_id(0) * BM + tl.arange(0, BM)
    row_ok = pos < count
    if INDEXED:
        tok = tl.load(index_ptr + pos, mask=row_ok, other=0)
    else:
        tok = pos
    a_s = a_ptr + pid_s * A_SLICE
    h_lo = pid_k * K_PER
    ws_k = ws_ptr + pid_s * WS_SLICE + (pid_k * T + ws_row0) * R_PAD
    if RANK_SKIP:
        ranks = tl.load(ranks_ptr + tok, mask=row_ok, other=0)
        tile_rank = tl.maximum(tl.max(ranks, axis=0).to(tl.int32), force_rank)
        if tile_rank > 0:
            if tile_rank <= 16:
                _splitk_shrink_part(x_ptr, a_s, ws_k, tok, pos, row_ok, H_IN, r_limit, h_lo, K_PER, BM=BM, BH=BH, R=16, R_PAD=R_PAD)
            elif tile_rank <= 32:
                if R_PAD >= 32:
                    _splitk_shrink_part(x_ptr, a_s, ws_k, tok, pos, row_ok, H_IN, r_limit, h_lo, K_PER, BM=BM, BH=BH, R=32, R_PAD=R_PAD)
            elif tile_rank <= 64:
                if R_PAD >= 64:
                    _splitk_shrink_part(x_ptr, a_s, ws_k, tok, pos, row_ok, H_IN, r_limit, h_lo, K_PER, BM=BM, BH=BH, R=64, R_PAD=R_PAD)
            elif tile_rank <= 128:
                if R_PAD >= 128:
                    _splitk_shrink_part(x_ptr, a_s, ws_k, tok, pos, row_ok, H_IN, r_limit, h_lo, K_PER, BM=BM, BH=BH, R=128, R_PAD=R_PAD)
            else:
                if R_PAD >= 256:
                    _splitk_shrink_part(x_ptr, a_s, ws_k, tok, pos, row_ok, H_IN, r_limit, h_lo, K_PER, BM=BM, BH=BH, R=256, R_PAD=R_PAD)
    elif RANK_PROBE == 1:
        ranks = tl.load(ranks_ptr + tok, mask=row_ok, other=0)
        kept = row_ok & (tl.max(ranks, axis=0) >= 0)  # always true; uses the read without a branch
        _splitk_shrink_part(x_ptr, a_s, ws_k, tok, pos, kept, H_IN, r_limit, h_lo, K_PER, BM=BM, BH=BH, R=R, R_PAD=R_PAD)
    elif RANK_PROBE == 2:
        ranks = tl.load(ranks_ptr + tok, mask=row_ok, other=0)
        if tl.maximum(tl.max(ranks, axis=0).to(tl.int32), force_rank) > 0:
            _splitk_shrink_part(x_ptr, a_s, ws_k, tok, pos, row_ok, H_IN, r_limit, h_lo, K_PER, BM=BM, BH=BH, R=R, R_PAD=R_PAD)
    else:
        _splitk_shrink_part(x_ptr, a_s, ws_k, tok, pos, row_ok, H_IN, r_limit, h_lo, K_PER, BM=BM, BH=BH, R=R, R_PAD=R_PAD)


@triton.jit
def _splitk_store_tile(v_in, b_s, out_ptr, tok, row_ok, k, k_ok, col_start, n_cols, out_col0, N_MAX, OUT_STRIDE,
                       BN: tl.constexpr, ADD_OUT: tl.constexpr):
    cols = col_start + tl.arange(0, BN)
    col_ok = cols < n_cols
    b = tl.load(b_s + k[:, None] * N_MAX + cols[None, :], mask=k_ok[:, None] & col_ok[None, :], other=0.0)
    acc = tl.dot(v_in, b, input_precision="ieee")
    ptrs = out_ptr + tok[:, None] * OUT_STRIDE + out_col0 + cols[None, :]
    mask = row_ok[:, None] & col_ok[None, :]
    if ADD_OUT:
        acc += tl.load(ptrs, mask=mask, other=0.0).to(tl.float32)
    tl.store(ptrs, acc, mask=mask)


@triton.jit
def _splitk_expand_part(ws_s, scale_tab_ptr, b_s, out_ptr, tok, pos, row_ok, ranks, T, N_MAX, OUT_STRIDE, r_limit, SPLIT_K,
                        out_col0, n_cols, col_base, cols_per_prog, BM: tl.constexpr, BN: tl.constexpr, R: tl.constexpr,
                        R_PAD: tl.constexpr, HAS_SCALE: tl.constexpr, ADD_OUT: tl.constexpr, LOOP: tl.constexpr):
    # Sum the partials, mask, scale, expand over R rank rows.
    k = tl.arange(0, R)
    k_ok = k < r_limit
    v = tl.zeros((BM, R), dtype=tl.float32)
    for split in range(0, SPLIT_K):
        v += tl.load(ws_s + split * T * R_PAD + pos[:, None] * R_PAD + k[None, :], mask=row_ok[:, None], other=0.0)
    v = tl.where(k[None, :] < ranks[:, None], v, 0.0)
    if HAS_SCALE:
        scale = tl.load(scale_tab_ptr + ranks, mask=row_ok, other=0.0)
        v = v * scale[:, None]
    v_in = v.to(out_ptr.dtype.element_ty)
    if LOOP:
        for col_start in range(0, cols_per_prog, BN):
            _splitk_store_tile(v_in, b_s, out_ptr, tok, row_ok, k, k_ok, col_base + col_start, n_cols, out_col0, N_MAX,
                               OUT_STRIDE, BN=BN, ADD_OUT=ADD_OUT)
    else:
        # A loop that runs once still cost ~30% of the expand at 8192 tokens.
        _splitk_store_tile(v_in, b_s, out_ptr, tok, row_ok, k, k_ok, col_base, n_cols, out_col0, N_MAX,
                           OUT_STRIDE, BN=BN, ADD_OUT=ADD_OUT)


@triton.jit
def _splitk_zero_part(out_ptr, tok, row_ok, n_cols, out_col0, OUT_STRIDE, col_base, cols_per_prog,
                      BM: tl.constexpr, BN: tl.constexpr, LOOP: tl.constexpr):
    # A block whose ranks are all 0, when writing rather than adding.
    zeros = tl.zeros((BM, BN), dtype=out_ptr.dtype.element_ty)
    if LOOP:
        for col_start in range(0, cols_per_prog, BN):
            cols = col_base + col_start + tl.arange(0, BN)
            tl.store(out_ptr + tok[:, None] * OUT_STRIDE + out_col0 + cols[None, :], zeros, mask=row_ok[:, None] & (cols[None, :] < n_cols))
    else:
        cols = col_base + tl.arange(0, BN)
        tl.store(out_ptr + tok[:, None] * OUT_STRIDE + out_col0 + cols[None, :], zeros, mask=row_ok[:, None] & (cols[None, :] < n_cols))


@triton.jit(do_not_specialize=["force_rank"])
def _splitk_expand_kernel(
    ws_ptr,
    ranks_ptr,
    index_ptr,
    scale_tab_ptr,
    b_ptr,
    out_ptr,
    slice_off_ptr,
    slice_size_ptr,
    count,
    ws_row0,
    T,
    N_MAX,
    OUT_STRIDE,
    r_limit,
    force_rank,
    cols_per_prog,
    SPLIT_K,
    B_SLICE,
    WS_SLICE,
    BM: tl.constexpr,
    BN: tl.constexpr,
    R: tl.constexpr,
    R_PAD: tl.constexpr,
    HAS_SCALE: tl.constexpr,
    ADD_OUT: tl.constexpr,
    ALIGNED: tl.constexpr,
    LOOP: tl.constexpr,
    INDEXED: tl.constexpr,
    RANK_SKIP: tl.constexpr,
    RANK_PROBE: tl.constexpr,
):
    # Section 2, the expand. With LOOP each program walks a column strip; without it (above
    # EXPAND_TILED_MIN_TOKENS) each program owns one BM x BN output tile.
    pid_s = tl.program_id(2)
    out_col0 = tl.load(slice_off_ptr + pid_s)
    n_cols = tl.load(slice_size_ptr + pid_s)
    if ALIGNED:
        # Offsets and widths are multiples of 16 (checked on the host): tell the compiler, so
        # the output stores can be vectorized. Without it they are issued one element at a time.
        out_col0 = tl.multiple_of(out_col0, 16)
        n_cols = tl.multiple_of(n_cols, 16)
    if LOOP:
        col_base = tl.program_id(1) * cols_per_prog
    else:
        col_base = tl.program_id(1) * BN
    if col_base < n_cols:
        pos = tl.program_id(0) * BM + tl.arange(0, BM)
        row_ok = pos < count
        if INDEXED:
            tok = tl.load(index_ptr + pos, mask=row_ok, other=0)
        else:
            tok = pos
        ranks = tl.load(ranks_ptr + tok, mask=row_ok, other=0)
        ws_s = ws_ptr + pid_s * WS_SLICE + ws_row0 * R_PAD
        b_s = b_ptr + pid_s * B_SLICE
        if RANK_SKIP:
            tile_rank = tl.maximum(tl.max(ranks, axis=0).to(tl.int32), force_rank)
            if tile_rank == 0:
                if not ADD_OUT:
                    _splitk_zero_part(out_ptr, tok, row_ok, n_cols, out_col0, OUT_STRIDE, col_base, cols_per_prog, BM=BM, BN=BN, LOOP=LOOP)
            elif tile_rank <= 16:
                _splitk_expand_part(ws_s, scale_tab_ptr, b_s, out_ptr, tok, pos, row_ok, ranks, T, N_MAX, OUT_STRIDE, r_limit, SPLIT_K, out_col0, n_cols,
                                    col_base, cols_per_prog, BM=BM, BN=BN, R=16, R_PAD=R_PAD, HAS_SCALE=HAS_SCALE, ADD_OUT=ADD_OUT, LOOP=LOOP)
            elif tile_rank <= 32:
                if R_PAD >= 32:
                    _splitk_expand_part(ws_s, scale_tab_ptr, b_s, out_ptr, tok, pos, row_ok, ranks, T, N_MAX, OUT_STRIDE, r_limit, SPLIT_K, out_col0, n_cols,
                                        col_base, cols_per_prog, BM=BM, BN=BN, R=32, R_PAD=R_PAD, HAS_SCALE=HAS_SCALE, ADD_OUT=ADD_OUT, LOOP=LOOP)
            elif tile_rank <= 64:
                if R_PAD >= 64:
                    _splitk_expand_part(ws_s, scale_tab_ptr, b_s, out_ptr, tok, pos, row_ok, ranks, T, N_MAX, OUT_STRIDE, r_limit, SPLIT_K, out_col0, n_cols,
                                        col_base, cols_per_prog, BM=BM, BN=BN, R=64, R_PAD=R_PAD, HAS_SCALE=HAS_SCALE, ADD_OUT=ADD_OUT, LOOP=LOOP)
            elif tile_rank <= 128:
                if R_PAD >= 128:
                    _splitk_expand_part(ws_s, scale_tab_ptr, b_s, out_ptr, tok, pos, row_ok, ranks, T, N_MAX, OUT_STRIDE, r_limit, SPLIT_K, out_col0, n_cols,
                                        col_base, cols_per_prog, BM=BM, BN=BN, R=128, R_PAD=R_PAD, HAS_SCALE=HAS_SCALE, ADD_OUT=ADD_OUT, LOOP=LOOP)
            else:
                if R_PAD >= 256:
                    _splitk_expand_part(ws_s, scale_tab_ptr, b_s, out_ptr, tok, pos, row_ok, ranks, T, N_MAX, OUT_STRIDE, r_limit, SPLIT_K, out_col0, n_cols,
                                        col_base, cols_per_prog, BM=BM, BN=BN, R=256, R_PAD=R_PAD, HAS_SCALE=HAS_SCALE, ADD_OUT=ADD_OUT, LOOP=LOOP)
        elif RANK_PROBE == 1:
            kept = row_ok & (tl.max(ranks, axis=0) >= 0)  # always true; uses the maximum without a branch
            _splitk_expand_part(ws_s, scale_tab_ptr, b_s, out_ptr, tok, pos, kept, ranks, T, N_MAX, OUT_STRIDE, r_limit, SPLIT_K, out_col0, n_cols,
                                col_base, cols_per_prog, BM=BM, BN=BN, R=R, R_PAD=R_PAD, HAS_SCALE=HAS_SCALE, ADD_OUT=ADD_OUT, LOOP=LOOP)
        elif RANK_PROBE == 2:
            if tl.maximum(tl.max(ranks, axis=0).to(tl.int32), force_rank) == 0:
                if not ADD_OUT:
                    _splitk_zero_part(out_ptr, tok, row_ok, n_cols, out_col0, OUT_STRIDE, col_base, cols_per_prog, BM=BM, BN=BN, LOOP=LOOP)
            else:
                _splitk_expand_part(ws_s, scale_tab_ptr, b_s, out_ptr, tok, pos, row_ok, ranks, T, N_MAX, OUT_STRIDE, r_limit, SPLIT_K, out_col0, n_cols,
                                    col_base, cols_per_prog, BM=BM, BN=BN, R=R, R_PAD=R_PAD, HAS_SCALE=HAS_SCALE, ADD_OUT=ADD_OUT, LOOP=LOOP)
        else:
            _splitk_expand_part(ws_s, scale_tab_ptr, b_s, out_ptr, tok, pos, row_ok, ranks, T, N_MAX, OUT_STRIDE, r_limit, SPLIT_K, out_col0, n_cols,
                                col_base, cols_per_prog, BM=BM, BN=BN, R=R, R_PAD=R_PAD, HAS_SCALE=HAS_SCALE, ADD_OUT=ADD_OUT, LOOP=LOOP)


@functools.lru_cache(maxsize=None)
def _num_sms(device_index: int) -> int:
    return torch.cuda.get_device_properties(device_index).multi_processor_count


_SLICE_TABLES: dict[tuple, tuple[torch.Tensor, torch.Tensor]] = {}


def _slice_tables(sizes: tuple[int, ...], device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Column offset and width of each output slice, built once per layout and device."""
    key = (sizes, device)
    if key not in _SLICE_TABLES:
        offsets = [sum(sizes[:s]) for s in range(len(sizes))]
        _SLICE_TABLES[key] = (
            torch.tensor(offsets, dtype=torch.int32, device=device),
            torch.tensor(sizes, dtype=torch.int32, device=device),
        )
    return _SLICE_TABLES[key]


def _scale_table(lora: MatryoshkaLoRA, device: torch.device) -> torch.Tensor | None:
    """scale_table[r] = scale for rank r, built once per adapter and device, then reused.

    Serving code would build this when the adapter loads. Rebuilding it per call (as
    token_scales does) costs several tiny launches.
    """
    if lora.scale_per_rank is None:
        return None
    key = (tuple(sorted(lora.scale_per_rank.items())), device)
    cached = getattr(lora, "_rf1_scale_table", None)
    if cached is None or cached[0] != key:
        table = torch.zeros(lora.r_max + 1, dtype=torch.float32)
        for r, s in lora.scale_per_rank.items():
            table[r] = s
        cached = (key, table.to(device))
        lora._rf1_scale_table = cached
    return cached[1]


# Per-width launch settings (bench/tune_blocks.py). TUNED maps (width, token range) to settings
# that override the defaults below; it is filled from rankfuse/kernels/tuned_a100.py only on the
# GPU it was tuned on, so other GPUs keep the default rules. Every split-K kernel looks settings up
# here: RF1, rf2_segment and rf2_index at the batch's width, per-bucket kernels at each bucket's.
TOKEN_RANGES = (128, 1024, 4096)  # upper bounds of ranges 0..2; range 3 is everything above
TUNED: dict[tuple[int, int], dict] = {}
TUNED_GPU = ""
if os.environ.get("RANKFUSE_TUNED", "1") != "0":  # RANKFUSE_TUNED=0: default rules (before/after runs)
    try:
        from rankfuse.kernels.tuned_a100 import GPU as TUNED_GPU, TUNED  # noqa: F811
    except ImportError:
        pass


def _token_range(num_tokens: int) -> int:
    for i, hi in enumerate(TOKEN_RANGES):
        if num_tokens <= hi:
            return i
    return len(TOKEN_RANGES)


@functools.lru_cache(maxsize=None)
def _gpu_name(device_index: int) -> str:
    return torch.cuda.get_device_name(device_index)


def _config(width: int, num_tokens: int, device_index: int = 0, bm: int | None = None, bn: int | None = None) -> dict:
    """Launch settings for one group of num_tokens tokens at `width` rank rows.

    Keys: bm (tokens per program), shrink_warps, bh and stages (None: the shrink-tile rule),
    bn and expand_warps for the tiled expand (None: EXPAND_TILED_BLOCK_N / _WARPS), loop_expand
    (True: the column-loop expand even above EXPAND_TILED_MIN_TOKENS). bm and bn are the caller's
    defaults when there is no tuned entry (None: _block_m and the module rule). Derived key: tiled,
    whether the expand runs one tile per program (above EXPAND_TILED_MIN_TOKENS, unless loop_expand)."""
    cfg = dict(bm=_block_m(num_tokens, width) if bm is None else bm, shrink_warps=4, bh=None, stages=None,
               bn=bn, expand_warps=None, loop_expand=False)
    if TUNED and _gpu_name(device_index) == TUNED_GPU:
        cfg.update(TUNED.get((width, _token_range(num_tokens)), {}))
    cfg["tiled"] = num_tokens > EXPAND_TILED_MIN_TOKENS and not cfg["loop_expand"]
    return cfg


def _block_m(num_tokens: int, r_pad: int) -> int:
    # Small token blocks for decode; larger ones for prefill, but keep v [BM, R_PAD] in fp32
    # registers at <= 32 KiB per program.
    if num_tokens <= 128:
        return 16
    if r_pad <= 64:
        return 64
    return 32 if r_pad <= 128 else 16


@functools.lru_cache(maxsize=None)
def _max_shared_mem(device_index: int) -> int:
    return triton.runtime.driver.active.utils.get_device_properties(device_index)["max_shared_mem"]


def _splitk_shrink_tiles(block_m: int, r_pad: int, elem_size: int, device_index: int,
                         bh: int | None = None, stages: int | None = None) -> tuple[int, int]:
    """(BH, num_stages) for the split-K shrink: SPLITK_BLOCK_H and SPLITK_STAGES (or the given
    values), reduced while the x and A_t tiles of all pipeline stages would exceed ~70% of
    shared memory."""
    budget = int(0.7 * _max_shared_mem(device_index))
    bh = SPLITK_BLOCK_H if bh is None else bh
    stages = SPLITK_STAGES if stages is None else stages
    while stages > 2 and (block_m + r_pad) * bh * elem_size * stages > budget:
        stages -= 1
    while bh > 32 and (block_m + r_pad) * bh * elem_size * stages > budget:
        bh //= 2
    return bh, stages


def _split_count(h_in: int, tiled: bool, grid_tiles: int, n_slices: int, num_sms: int, bh: int,
                 split_k: int | None = None) -> tuple[int, int]:
    """(S, K_PER): shrink slices of h_in in whole BH chunks, for grid_tiles token blocks."""
    if split_k is None:
        split_k = max(MIN_SPLIT_K_TILED if tiled else 1, min(MAX_SPLIT_K, SPLITK_WAVES * num_sms // (grid_tiles * n_slices)))
    k_per = triton.cdiv(triton.cdiv(h_in, split_k), bh) * bh  # whole BH chunks per slice
    return triton.cdiv(h_in, k_per), k_per  # no empty slices


def splitk_pass(x, A_t, B, token_ranks, out, add, sizes, scale_table, ws, r_limit, r_pad, split_k, k_per, block_m, bh, stages,
                *, index=None, count=None, ws_row0=0, grid_tiles=None, rank=None, rank_skip=False, rank_probe=0, force_rank=0, block_n=None,
                shrink_warps=4, expand_warps=None, tiled=None):
    """Launch the two split-K kernels for one group of tokens; every RF1 and RF2 variant comes here.

    Tokens: the batch in order (index None), or index[:count] through a lookup, with partials in
    workspace rows ws_row0 + position. Rank width: R_PAD; or `rank` rows for this group; or, with
    rank_skip, each block's own bucket at run time, never below force_rank. rank_probe keeps one
    width and adds part of the rank-skipping path, to measure it: 1 the rank read, 2 also one
    branch. grid_tiles is the token
    block count across all groups launched together; block_n and expand_warps override the tiled
    expand's tile and warps, shrink_warps the shrink's warps, tiled the expand mode (None: tiled
    above EXPAND_TILED_MIN_TOKENS; all from _config).
    """
    num_tokens, h_in = x.shape
    n_slices, r_max, _ = A_t.shape
    n_max = B.shape[2]
    device_index = x.device.index or 0
    count = num_tokens if count is None else count
    m_tiles = triton.cdiv(count, block_m)
    ws_slice = split_k * num_tokens * r_pad
    r = r_pad if rank is None else rank
    # When a table goes unused, another pointer stands in for it.
    index_ptr = token_ranks if index is None else index
    _splitk_shrink_kernel[(m_tiles, split_k, n_slices)](
        x, A_t, token_ranks, index_ptr, ws, count, ws_row0, num_tokens, h_in, r_limit, force_rank, k_per, r_max * h_in, ws_slice,
        BM=block_m, BH=bh, R=r, R_PAD=r_pad, INDEXED=index is not None, RANK_SKIP=rank_skip, RANK_PROBE=rank_probe, num_warps=shrink_warps, num_stages=stages,
    )

    widest = max(sizes)
    offsets, widths = _slice_tables(sizes, x.device)
    # When there is no scale, out stands in for the unused table pointer.
    scales = out if scale_table is None else scale_table
    aligned = USE_ALIGNED_HINT and all(s % 16 == 0 for s in sizes)
    if tiled is None:
        tiled = num_tokens > EXPAND_TILED_MIN_TOKENS
    if tiled:
        # One tile per program; narrow the tile while B's [R_PAD, BN] tile would take more
        # than ~35% of shared memory (fp32, r_max 128-256, smaller GPUs).
        guard_r = r_pad if block_n is None else r
        block_n = EXPAND_TILED_BLOCK_N if block_n is None else block_n
        while block_n > 64 and guard_r * block_n * x.element_size() > 0.35 * _max_shared_mem(device_index):
            block_n //= 2
        cols_per_prog, warps = block_n, EXPAND_TILED_WARPS if expand_warps is None else expand_warps
    else:
        block_n, warps = EXPAND_BLOCK_N, EXPAND_WARPS
        n_tiles = triton.cdiv(widest, block_n)
        tiles = m_tiles if grid_tiles is None else grid_tiles
        n_split = min(n_tiles, max(1, EXPAND_WAVES * _num_sms(device_index) // (tiles * n_slices)))
        cols_per_prog = triton.cdiv(n_tiles, n_split) * block_n
    _splitk_expand_kernel[(m_tiles, triton.cdiv(widest, cols_per_prog), n_slices)](
        ws, token_ranks, index_ptr, scales, B, out, offsets, widths, count, ws_row0,
        num_tokens, n_max, out.stride(0), r_limit, force_rank, cols_per_prog, split_k, r_max * n_max, ws_slice,
        BM=block_m, BN=block_n, R=r, R_PAD=r_pad, HAS_SCALE=scale_table is not None, ADD_OUT=add,
        ALIGNED=aligned, LOOP=not tiled, INDEXED=index is not None, RANK_SKIP=rank_skip, RANK_PROBE=rank_probe, num_warps=warps, num_stages=2,
    )
    return out


def launch(x, A_t, B, token_ranks, out, add, sizes, r_limit, width, scale_table=None, split_k=None, *,
           rank_skip=False, force_rank=0, rank_probe=0, index=None):
    """Run the two kernels over the rows of x at `width` rank rows; returns out (section 2).

    With the switches off this is RF1 on these rows, "generic RF1": rf1_fused runs it on the whole
    batch at the batch's width, rf2_ranges once per bucket on that bucket's rows at the bucket's
    width. The keyword switches are the in-kernel RF2 variants (section 4) and are set only by
    rankfuse_rf2_segment.py and rankfuse_rf2_index.py: rank_skip (each block at its own bucket),
    force_rank (no block below this rank: the full-width control), rank_probe (diagnostics) and
    index (read tokens through this rank-sorted order). Inputs are taken as checked (check_call):
    A_t [S, r_max, h_in], B [S, r_max, n_max], sizes the S slice widths, r_limit <= width, and
    split_k None (automatic) or a positive slice count."""
    num_tokens, h_in = x.shape
    n_slices = A_t.shape[0]
    device_index = x.device.index or 0
    cfg = _config(width, num_tokens, device_index)
    block_m = cfg["bm"]
    m_tiles = triton.cdiv(num_tokens, block_m)
    bh, stages = _splitk_shrink_tiles(block_m, width, x.element_size(), device_index, cfg["bh"], cfg["stages"])
    tiled = cfg["tiled"]
    split_k, k_per = _split_count(h_in, tiled, m_tiles, n_slices, _num_sms(device_index), bh, split_k)
    ws = torch.empty((n_slices, split_k, num_tokens, width), dtype=torch.float32, device=x.device)
    return splitk_pass(x, A_t, B, token_ranks, out, add, sizes, scale_table, ws, r_limit, width, split_k, k_per, block_m, bh, stages,
                       index=index, rank_skip=rank_skip, rank_probe=rank_probe, force_rank=force_rank,
                       block_n=cfg["bn"], shrink_warps=cfg["shrink_warps"], expand_warps=cfg["expand_warps"],
                       tiled=tiled)


@dataclass
class Call:
    """A checked call: what check_call returns and launch takes."""

    A_t: torch.Tensor  # [S, r_max, h_in]
    B: torch.Tensor  # [S, r_max, n_max]
    sizes: tuple[int, ...]  # output columns of each slice
    out: torch.Tensor  # [T, sum(sizes)]
    r_limit: int  # batch maximum rank
    width: int  # r_limit rounded up to 16/32/64/128/256: the batch's bucket
    empty: bool  # no tokens: nothing to launch, return out as is


def check_call(
    x: torch.Tensor,
    A_t: torch.Tensor,
    B: torch.Tensor,
    token_ranks: torch.Tensor,
    *,
    out: torch.Tensor | None = None,
    add: bool = False,
    slice_sizes: list[int] | tuple[int, ...] | None = None,
    r_limit: int | None = None,
) -> Call:
    """Check one call's inputs, allocate out if needed, and find the batch's width (section 5).

    x [T, h_in]; A_t [r_max, h_in] or [S, r_max, h_in]; B [r_max, h_out] or [S, r_max, n_max];
    token_ranks [T]. Without r_limit this pays one host sync to read the batch maximum rank; a
    serving engine passes it, which leaves the call with no host sync (CUDA-graph capturable)."""
    if A_t.dim() == 2:
        A_t = A_t.unsqueeze(0)
    if B.dim() == 2:
        B = B.unsqueeze(0)
    n_slices, r_max, h_in = A_t.shape
    if B.dim() != 3 or B.shape[0] != n_slices or B.shape[1] != r_max:
        raise ValueError(f"B must be [{n_slices}, {r_max}, n] to match A_t {tuple(A_t.shape)}")
    n_max = B.shape[2]
    sizes = tuple(int(s) for s in slice_sizes) if slice_sizes is not None else (n_max,) * n_slices
    if len(sizes) != n_slices or not all(0 < s <= n_max for s in sizes):
        raise ValueError(f"slice_sizes must give {n_slices} widths in [1, {n_max}], got {sizes}")

    if not x.is_cuda or x.ndim != 2 or x.shape[1] != h_in:
        raise ValueError(f"x must be a CUDA tensor of shape [T, {h_in}]")
    if x.dtype not in SUPPORTED_DTYPES or A_t.dtype != x.dtype or B.dtype != x.dtype:
        raise ValueError("x, A_t, and B must share a supported floating dtype")
    if token_ranks.ndim != 1 or token_ranks.numel() != x.shape[0]:
        raise ValueError("token_ranks must be [T]")
    if token_ranks.dtype not in (torch.int32, torch.int64):
        raise ValueError("token_ranks must be int32 or int64")
    if any(t.device != x.device for t in (A_t, B, token_ranks)):
        raise ValueError("all inputs must be on the same CUDA device")
    if not all(t.is_contiguous() for t in (x, A_t, B, token_ranks)):
        raise ValueError("x, A_t, B, and token_ranks must be contiguous")

    num_tokens = x.shape[0]
    total = sum(sizes)
    if out is None:
        if add:
            raise ValueError("add=True needs an existing out to add into")
        out = torch.empty((num_tokens, total), dtype=x.dtype, device=x.device)
    elif (
        tuple(out.shape) != (num_tokens, total)
        or out.dtype != x.dtype
        or out.device != x.device
        or out.stride(1) != 1
    ):
        raise ValueError(f"out must be [{num_tokens}, {total}] {x.dtype} with unit column stride")
    if num_tokens == 0:
        return Call(A_t, B, sizes, out, 0, 16, True)

    # Batch maximum rank. min and max come back in one transfer (one host sync).
    if r_limit is None:
        lo, r_limit = torch.stack(torch.aminmax(token_ranks)).tolist()
        if lo < 0 or r_limit > r_max:
            raise ValueError(f"token ranks must be in [0, {r_max}]")
    elif not 0 <= r_limit <= r_max:
        raise ValueError(f"r_limit must be in [0, {r_max}]")
    width = bucket_width(r_limit)
    if width > MAX_R_PAD:
        raise ValueError(f"ranks above {MAX_R_PAD} are not supported")
    return Call(A_t, B, sizes, out, r_limit, width, False)


def bucket_width(rank: int) -> int:
    """Rank rows a group whose maximum rank is `rank` runs at: 16/32/64/128/256 (tl.dot needs >= 16)."""
    return max(16, triton.next_power_of_2(max(rank, 1)))
