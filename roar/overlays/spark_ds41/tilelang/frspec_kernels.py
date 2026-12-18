# ROAR modifications for DeepSeek-V4.1-Flash-1214 TP2. See roar/NOTICE-ROAR.
# SPDX-License-Identifier: Apache-2.0
# Derived from spark-ds41f:1214 tilelang/vocab.py.
"""FR-Spec projection kernels. All variable rows are device-resident.
P indexes packed slots. N indexes original shard columns. Padded slots map to N.
The GEMM K order and accumulator layouts match the 1214 16x32 kernels.
"""
import tilelang
import tilelang.language as T

from . import pdl
from .vocab import (
    GROUP, HALF, VEC, SHARED_MEMORY, shared_memory_bytes, _GREEDY_HEADER,
    _EVICT_FIRST_16B_HEADER, _SINGLE_TILE_EVICT_MIN_ELEMS,
)

_FR_HEADER = _GREEDY_HEADER + r"""
#define fr_base_clocal(BM, BN, THREADS, BF, ...) \
  vllm_vocab_screen_tile_epilogue<BM, BN, THREADS, BF>(C_local, __VA_ARGS__)
#define fr_markov_clocal(BM, BN, THREADS, BF, ...) \
  vllm_vocab_markov_screen_tile_epilogue<BM, BN, THREADS, BF>(C_local, __VA_ARGS__)
#define fr_exceptions_clocal(BM, BN, THREADS, N, K, ...) \
  vllm_vocab_apply_row_exceptions<BM, BN, THREADS, N, K>(C_local, __VA_ARGS__)
"""


@tilelang.jit(
    pass_configs={
        tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
    }
)
def fr_q8_screen(
    N: int,
    P: int,
    K: int,
    core: int,
    dynamic: bool,
    block_M: int = 16,
    block_N: int = 32,
    num_stages: int = 4,
    threads: int = 128,
    step_groups: int = 2,
    act_stages: int | None = None,
    out_dtype: T.dtype = T.bfloat16,
):
    assert P > core and core % 32 == P % 32 == 0
    assert block_M == 16 and block_N == 32 and threads == 128 and step_groups == 2
    assert not dynamic or num_stages == 1
    source = N if dynamic else core
    launch = (P - core if dynamic else core) // block_N
    offset = core // block_N if dynamic else 0
    steps = K // (GROUP * step_groups)
    STEP = GROUP * step_groups
    slices = HALF // VEC
    items = block_N * step_groups * slices
    num_tiles = (N + block_N - 1) // block_N
    warps_n = (threads // 32) // (1 if block_M == 16 else 2)
    M = T.dynamic("M")

    @T.prim_func
    def vocab_fr_q8_screen(
        A: T.Tensor((M, K), T.bfloat16),
        W_q: T.Tensor((source, K), T.uint8),
        row_scale: T.Tensor((source,), T.float32),
        row_bound: T.Tensor((source,), T.float32),
        x_norm: T.Tensor((M,), T.float32),
        cut_cols: T.Tensor((M,), T.int32),
        partial_vals: T.Tensor((M, num_tiles), T.float32),
        partial_idxs: T.Tensor((M, num_tiles), T.int32),
        tile_max_u: T.Tensor((M, num_tiles), T.float32),
        u_buf: T.Tensor((M, N), T.float32),
        vocab: T.int32,
        cols: T.Tensor((P,), T.int32),
    ):
        with T.Kernel(
            launch, T.ceildiv(M, block_M), threads=threads
        ) as (bx, by):
            pdl.chain()
            T.import_source(
                _FR_HEADER
                + (
                    _EVICT_FIRST_16B_HEADER
                    if (block_M == 16 and N * K > _SINGLE_TILE_EVICT_MIN_ELEMS)
                    else ""
                )
            )
            A_shared = T.alloc_shared((block_M, STEP), T.bfloat16)
            q_shared = T.alloc_shared((block_N, STEP), T.uint8)
            B_shared = T.alloc_shared((block_N, STEP), T.bfloat16)
            smem_v = T.alloc_shared((block_M * warps_n,), T.float32)
            smem_i = T.alloc_shared((block_M * warps_n,), T.int32)
            smem_u = T.alloc_shared((block_M * warps_n,), T.float32)
            C_local = T.alloc_fragment((block_M, block_N), T.float32)
            low_a = T.alloc_local((VEC,), T.uint8)
            low_b = T.alloc_local((VEC,), T.uint8)
            out_a = T.alloc_local((VEC,), T.bfloat16)
            out_b = T.alloc_local((VEC,), T.bfloat16)
            tx = T.get_thread_binding()
            tile = bx + offset
            if cols[tile * 32] < N:
                T.clear(C_local)
                last = num_stages - 1
                act_stage = 0 if act_stages is None else last - act_stages + 1
                for s in (
                    T.serial(steps)
                    if num_stages <= 1
                    else T.Pipelined(
                        steps, order=[0, 1, 2, 3], stage=[act_stage, 0, last, last]
                    )
                ):
                    T.copy(A[by * block_M, s * STEP], A_shared)
                    if dynamic:
                        # Four 16-byte vectors per thread cover [32,256].
                        for it in T.serial(4):
                            vec = it * 128 + tx
                            j_src = vec // 16
                            c_src = (vec % 16) * 16
                            src = T.min(cols[tile * 32 + j_src], N - 1)
                            for v in T.vectorized(16):
                                q_shared[j_src, c_src + v] = W_q[src, s * STEP + c_src + v]
                    else:
                        T.copy(W_q[bx * block_N, s * STEP], q_shared)
                    for step in T.serial(T.ceildiv(items, threads)):
                        item = step * threads + tx
                        if items % threads == 0 or item < items:
                            j = item // (step_groups * slices)
                            g = item // slices % step_groups
                            c = item % slices * VEC
                            for v in T.vectorized(VEC):
                                low_a[v] = q_shared[j, g * GROUP + c + v]
                            for v in T.vectorized(VEC):
                                low_b[v] = q_shared[j, g * GROUP + HALF + c + v]
                            T.call_extern(
                                "handle",
                                "vllm_vocab_decode_q8_vec16",
                                T.address_of(low_a[0]),
                                T.address_of(low_b[0]),
                                T.address_of(out_a[0]),
                                T.address_of(out_b[0]),
                            )
                            for v in T.vectorized(VEC):
                                B_shared[j, g * GROUP + c + v] = out_a[v]
                            for v in T.vectorized(VEC):
                                B_shared[j, g * GROUP + HALF + c + v] = out_b[v]
                    T.gemm(A_shared, B_shared, C_local, transpose_B=True)
                T.call_extern(
                    "handle",
                    "fr_base_clocal",
                    block_M,
                    block_N,
                    threads,
                    1 if out_dtype != T.float32 else 0,
                    T.address_of(row_scale[0]),
                    T.address_of(row_bound[0]),
                    T.address_of(x_norm[0]),
                    T.address_of(cut_cols[0]),
                    T.address_of(u_buf[0, 0]),
                    T.address_of(smem_v[0]),
                    T.address_of(smem_i[0]),
                    T.address_of(smem_u[0]),
                    T.address_of(partial_vals[0, 0]),
                    T.address_of(partial_idxs[0, 0]),
                    T.address_of(tile_max_u[0, 0]),
                    by,
                    tile,
                    M,
                    N,
                    vocab,
                    num_tiles,
                    tx,
                    T.address_of(cols[0]),
                    0 if dynamic else 1,
                )
            else:
                if tx < 16 and by * 16 + tx < M:
                    partial_vals[by * 16 + tx, tile] = T.float32(-1e30)
                    partial_idxs[by * 16 + tx, tile] = 2147483647
                    tile_max_u[by * 16 + tx, tile] = T.float32(-1e30)

    return vocab_fr_q8_screen


@tilelang.jit(
    pass_configs={
        tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
    }
)
def fr_packed_markov(
    N: int,
    P: int,
    K: int,
    exponent_base: int,
    block_M: int = 16,
    block_N: int = 32,
    num_stages: int = 1,
    threads: int = 128,
    step_groups: int = 1,
    act_stages: int | None = None,
    out_dtype: T.dtype = T.bfloat16,
):
    """Markov bias projection combined with pre-screened ``U_base[M, N]`` upper
    bounds to emit exact ``bias_buf``, certified Markov upper bounds ``u_buf``,
    tile max upper bounds, and candidate argmax partials."""
    assert step_groups == 1
    assert (
        shared_memory_bytes(
            block_M, block_N, num_stages, step_groups, act_stages=act_stages
        )
        <= SHARED_MEMORY
    )
    steps = K // (GROUP * step_groups)
    STEP = GROUP * step_groups
    row_bytes = K + K // 2
    base_minus_one = exponent_base - 1
    out_bf16 = 1 if out_dtype != T.float32 else 0
    slices = HALF // VEC
    items = block_N * step_groups * slices
    assert K == 256 and threads == 128 and block_M == 16 and block_N == 32
    assert num_stages == 1 and P % 32 == 0
    num_tiles = P // block_N
    warps_n = (threads // 32) // (1 if block_M == 16 else 2)
    M = T.dynamic("M")
    E = T.dynamic("E")

    @T.prim_func
    def vocab_fr_packed_markov(
        A: T.Tensor((M, K), T.bfloat16),
        W: T.Tensor((N, row_bytes), T.uint8),
        exception_rows: T.Tensor((E,), T.int32),
        exception_entries: T.Tensor((E,), T.int32),
        row_offsets: T.Tensor((N + 1,), T.int32),
        U_base: T.Tensor((M, N), T.float32),
        row_bound: T.Tensor((N,), T.float32),
        x_norm: T.Tensor((M,), T.float32),
        bias_buf: T.Tensor((M, N), T.float32),
        u_buf: T.Tensor((M, N), T.float32),
        partial_vals: T.Tensor((M, num_tiles), T.float32),
        partial_idxs: T.Tensor((M, num_tiles), T.int32),
        tile_max_u: T.Tensor((M, num_tiles), T.float32),
        active_count: T.Tensor((1,), T.int32),
        cut_cols: T.Tensor((M,), T.int32),
        vocab: T.int32,
        cols: T.Tensor((P,), T.int32),
    ):
        with T.Kernel(
            num_tiles, T.ceildiv(M, block_M), threads=threads
        ) as (bx, by):
            pdl.chain()
            T.import_source(
                _FR_HEADER
                + (
                    _EVICT_FIRST_16B_HEADER
                    if (block_M == 16 and N * K > _SINGLE_TILE_EVICT_MIN_ELEMS)
                    else ""
                )
            )
            A_shared = T.alloc_shared((block_M, STEP), T.bfloat16)
            low_shared = T.alloc_shared((block_N, STEP), T.uint8)
            code_shared = T.alloc_shared((block_N, STEP // 2), T.uint8)
            B_shared = T.alloc_shared((block_N, STEP), T.bfloat16)
            smem_v = T.alloc_shared((block_M * warps_n,), T.float32)
            smem_i = T.alloc_shared((block_M * warps_n,), T.int32)
            smem_u = T.alloc_shared((block_M * warps_n,), T.float32)
            C_local = T.alloc_fragment((block_M, block_N), T.float32)
            C_round = T.alloc_fragment((block_M, block_N), out_dtype)
            low_a = T.alloc_local((VEC,), T.uint8)
            low_b = T.alloc_local((VEC,), T.uint8)
            codes = T.alloc_local((VEC,), T.uint8)
            out_a = T.alloc_local((VEC,), T.bfloat16)
            out_b = T.alloc_local((VEC,), T.bfloat16)
            tx = T.get_thread_binding()
            if cols[bx * 32] < N:
                T.clear(C_local)
                last = num_stages - 1
                act_stage = 0 if act_stages is None else last - act_stages + 1
                for s in (
                    T.serial(steps)
                    if num_stages <= 1
                    else T.Pipelined(
                        steps, order=[0, 1, 2, 3, 4], stage=[act_stage, 0, 0, last, last]
                    )
                ):
                    T.copy(A[by * block_M, s * STEP], A_shared)
                    for it in T.serial(2):
                        vec = it * 128 + tx
                        j_src = vec // 8
                        c_src = vec % 8 * 16
                        src = T.min(cols[bx * 32 + j_src], N - 1)
                        for v in T.vectorized(16):
                            low_shared[j_src, c_src + v] = W[src, s * STEP + c_src + v]
                    j_code = tx // 4
                    c_code = tx % 4 * 16
                    src_code = T.min(cols[bx * 32 + j_code], N - 1)
                    for v in T.vectorized(16):
                        code_shared[j_code, c_code + v] = W[src_code, K + s * 64 + c_code + v]
                    for step in T.serial(T.ceildiv(items, threads)):
                        item = step * threads + tx
                        if items % threads == 0 or item < items:
                            j = item // (step_groups * slices)
                            g = item // slices % step_groups
                            c = item % slices * VEC
                            for v in T.vectorized(VEC):
                                low_a[v] = low_shared[j, g * GROUP + c + v]
                            for v in T.vectorized(VEC):
                                low_b[v] = low_shared[j, g * GROUP + HALF + c + v]
                            for v in T.vectorized(VEC):
                                codes[v] = code_shared[j, g * HALF + c + v]
                            T.call_extern(
                                "handle",
                                f"vllm_vocab_decode_vec16<{base_minus_one}>",
                                T.address_of(low_a[0]),
                                T.address_of(low_b[0]),
                                T.address_of(codes[0]),
                                T.address_of(out_a[0]),
                                T.address_of(out_b[0]),
                            )
                            for v in T.vectorized(VEC):
                                B_shared[j, g * GROUP + c + v] = out_a[v]
                            for v in T.vectorized(VEC):
                                B_shared[j, g * GROUP + HALF + c + v] = out_b[v]
                    T.gemm(A_shared, B_shared, C_local, transpose_B=True)
                T.call_extern(
                    "handle",
                    "fr_exceptions_clocal",
                    block_M,
                    block_N,
                    threads,
                    N,
                    K,
                    T.address_of(A[0, 0]),
                    T.address_of(exception_rows[0]),
                    T.address_of(exception_entries[0]),
                    T.address_of(row_offsets[0]),
                    by,
                    bx,
                    M,
                    E,
                    tx,
                    T.address_of(cols[0]),
                )
                if out_dtype != T.float32:
                    T.copy(C_local, C_round)
                    T.copy(C_round, C_local)
                T.call_extern(
                    "handle",
                    "fr_markov_clocal",
                    block_M,
                    block_N,
                    threads,
                    out_bf16,
                    T.address_of(U_base[0, 0]),
                    T.address_of(row_bound[0]),
                    T.address_of(x_norm[0]),
                    T.address_of(bias_buf[0, 0]),
                    T.address_of(u_buf[0, 0]),
                    T.address_of(smem_v[0]),
                    T.address_of(smem_i[0]),
                    T.address_of(smem_u[0]),
                    T.address_of(partial_vals[0, 0]),
                    T.address_of(partial_idxs[0, 0]),
                    T.address_of(tile_max_u[0, 0]),
                    T.address_of(active_count[0]),
                    T.address_of(cut_cols[0]),
                    by,
                    bx,
                    M,
                    N,
                    vocab,
                    num_tiles,
                    tx,
                    T.address_of(cols[0]),
                )
            else:
                # Empty reserved tiles must never donate a stale threshold candidate.
                if tx < 16 and by * 16 + tx < M:
                    partial_vals[by * 16 + tx, bx] = T.float32(-1e30)
                    partial_idxs[by * 16 + tx, bx] = 2147483647
                    tile_max_u[by * 16 + tx, bx] = T.float32(-1e30)

    return vocab_fr_packed_markov


@tilelang.jit(
    pass_configs={
        tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
    }
)
def fr_bf16_markov(
    N: int,
    P: int,
    K: int,
    block_M: int = 16,
    block_N: int = 32,
    block_K: int = 256,
    num_stages: int = 1,
    threads: int = 128,
    out_dtype: T.dtype = T.bfloat16,
):
    """BF16 Markov screen counterpart of ``packed_vocab_markov_screen_partials``."""
    assert block_K == 256
    k_blocks = tilelang.cdiv(K, block_K)
    assert K == 256 and threads == 128 and block_M == 16 and block_N == 32
    assert num_stages == 1 and P % 32 == 0
    num_tiles = P // block_N
    warps_n = (threads // 32) // (1 if block_M == 16 else 2)
    out_bf16 = 1 if out_dtype != T.float32 else 0
    M = T.dynamic("M")

    @T.prim_func
    def vocab_fr_bf16_markov(
        A: T.Tensor((M, K), T.bfloat16),
        B: T.Tensor((N, K), T.bfloat16),
        U_base: T.Tensor((M, N), T.float32),
        row_bound: T.Tensor((N,), T.float32),
        x_norm: T.Tensor((M,), T.float32),
        bias_buf: T.Tensor((M, N), T.float32),
        u_buf: T.Tensor((M, N), T.float32),
        partial_vals: T.Tensor((M, num_tiles), T.float32),
        partial_idxs: T.Tensor((M, num_tiles), T.int32),
        tile_max_u: T.Tensor((M, num_tiles), T.float32),
        active_count: T.Tensor((1,), T.int32),
        cut_cols: T.Tensor((M,), T.int32),
        vocab: T.int32,
        cols: T.Tensor((P,), T.int32),
    ):
        with T.Kernel(
            num_tiles, T.ceildiv(M, block_M), threads=threads
        ) as (bx, by):
            pdl.chain()
            T.import_source(
                _FR_HEADER
                + (
                    _EVICT_FIRST_16B_HEADER
                    if (block_M == 16 and N * K > _SINGLE_TILE_EVICT_MIN_ELEMS)
                    else ""
                )
            )
            A_shared = T.alloc_shared((block_M, block_K), T.bfloat16)
            B_shared = T.alloc_shared((block_N, block_K), T.bfloat16)
            smem_v = T.alloc_shared((block_M * warps_n,), T.float32)
            smem_i = T.alloc_shared((block_M * warps_n,), T.int32)
            smem_u = T.alloc_shared((block_M * warps_n,), T.float32)
            C_local = T.alloc_fragment((block_M, block_N), T.float32)
            C_round = T.alloc_fragment((block_M, block_N), out_dtype)
            tx = T.get_thread_binding()
            if cols[bx * 32] < N:
                T.clear(C_local)
                for ko in (
                    T.serial(k_blocks)
                    if num_stages <= 1
                    else T.Pipelined(k_blocks, num_stages=num_stages)
                ):
                    T.copy(A[by * block_M, ko * block_K], A_shared)
                    for it in T.serial(8):
                        vec = it * 128 + tx
                        j_src = vec // 32
                        c_src = vec % 32 * 8
                        src = T.min(cols[bx * 32 + j_src], N - 1)
                        for v in T.vectorized(8):
                            B_shared[j_src, c_src + v] = B[src, ko * block_K + c_src + v]
                    T.gemm(A_shared, B_shared, C_local, transpose_B=True)
                if out_dtype != T.float32:
                    T.copy(C_local, C_round)
                    T.copy(C_round, C_local)
                T.call_extern(
                    "handle",
                    "fr_markov_clocal",
                    block_M,
                    block_N,
                    threads,
                    out_bf16,
                    T.address_of(U_base[0, 0]),
                    T.address_of(row_bound[0]),
                    T.address_of(x_norm[0]),
                    T.address_of(bias_buf[0, 0]),
                    T.address_of(u_buf[0, 0]),
                    T.address_of(smem_v[0]),
                    T.address_of(smem_i[0]),
                    T.address_of(smem_u[0]),
                    T.address_of(partial_vals[0, 0]),
                    T.address_of(partial_idxs[0, 0]),
                    T.address_of(tile_max_u[0, 0]),
                    T.address_of(active_count[0]),
                    T.address_of(cut_cols[0]),
                    by,
                    bx,
                    M,
                    N,
                    vocab,
                    num_tiles,
                    tx,
                    T.address_of(cols[0]),
                )
            else:
                # Empty reserved tiles must never donate a stale threshold candidate.
                if tx < 16 and by * 16 + tx < M:
                    partial_vals[by * 16 + tx, bx] = T.float32(-1e30)
                    partial_idxs[by * 16 + tx, bx] = 2147483647
                    tile_max_u[by * 16 + tx, bx] = T.float32(-1e30)

    return vocab_fr_bf16_markov


@tilelang.jit(
    pass_configs={
        tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
    }
)
def fr_compact(
    N: int,
    P: int,
    block_N: int = 32,
    grid_blocks: int = 64,
    threads: int = 256,
    max_rows: int = 256,
):
    num_tiles = P // block_N
    M = T.dynamic("M")

    @T.prim_func
    def vocab_fr_compact_tiles(
        row_thresh: T.Tensor((M,), T.float32),
        tile_max_u: T.Tensor((M, num_tiles), T.float32),
        u_buf: T.Tensor((M, N), T.float32),
        active_cols: T.Tensor((N,), T.int32),
        active_count: T.Tensor((1,), T.int32),
        vocab: T.int32,
        cols: T.Tensor((P,), T.int32),
    ):
        with T.Kernel(grid_blocks, threads=threads) as (block_idx,):
            pdl.chain()
            T.import_source(_GREEDY_HEADER)
            T_smem = T.alloc_shared((max_rows,), T.float32)
            tx = T.get_thread_binding()
            T.call_extern(
                "handle",
                f"vllm_vocab_compact_tiles<{grid_blocks}, {threads}, {block_N}, {max_rows}>",
                T.address_of(row_thresh[0]),
                T.address_of(tile_max_u[0, 0]),
                T.address_of(u_buf[0, 0]),
                T.address_of(active_cols[0]),
                T.address_of(active_count[0]),
                T.address_of(T_smem[0]),
                M,
                N,
                vocab,
                num_tiles,
                block_idx,
                tx,
                T.address_of(cols[0]),
            )

    return vocab_fr_compact_tiles
