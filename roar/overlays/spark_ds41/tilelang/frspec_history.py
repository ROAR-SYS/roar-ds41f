# ROAR modifications for DeepSeek-V4.1-Flash-1214 TP2. See roar/NOTICE-ROAR.
# SPDX-License-Identifier: Apache-2.0
"""Collect the committed token union, then compact in a deterministic order."""
import tilelang
import tilelang.language as T

from . import pdl

# A 2020-word bitset fits one block's work in eight rounds. Always overwrite
# the entire tail, including holes. This also makes overflow order reproducible.
_PACK = r"""
__device__ __forceinline__ void fr_pack(
    const int* bits, int* dst, int* sums, int tx) {
  const int lane = tx & 31;
  const int warp = tx >> 5;
  int base = 0;
  for (int first = 0; first < 2020; first += 256) {
    const int word = first + tx;
    unsigned int v = word < 2020 ? (unsigned int)bits[word] : 0u;
    const int n = __popc(v);
    int scan = n;
    #pragma unroll
    for (int off = 1; off < 32; off *= 2) {
      const int earlier = __shfl_up_sync(0xffffffffu, scan, off);
      if (lane >= off) scan += earlier;
    }
    if (lane == 31) sums[warp] = scan;
    __syncthreads();
    int pos = base + scan - n;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
      const int m = sums[w];
      if (w < warp) pos += m;
      base += m;
    }
    __syncthreads();
    while (v && pos < 2048) {
      dst[pos++] = word * 32 + __ffs(v) - 1;
      v &= v - 1;
    }
    if (base >= 2048) break;
  }
  for (int j = base + tx; j < 2048; j += 256) dst[j] = 64640;
}
"""


@tilelang.jit
def fr_mark(start: int):
    nr, slots, rows, stride, width = T.dynamic("nr, slots, rows, stride, width")

    @T.prim_func
    def fr_history(
        ids: T.Tensor((nr,), T.int64),
        lengths: T.Tensor((slots,), T.int32),
        history: T.StridedTensor((rows, width), (stride, 1), T.int32),
        core_bitmap: T.Tensor((64640,), T.int32),
        bits: T.Tensor((2020,), T.int32),
        veto: T.Tensor((1,), T.int32),
    ):
        with T.Kernel(32, threads=128) as bx:
            pdl.chain()
            tx = T.get_thread_binding()
            for r in T.serial(nr):
                slot = ids[r]
                if slot >= 0 and slot < slots and slot < rows:
                    length = T.max(0, T.min(lengths[slot], width))
                    for i in T.serial(T.ceildiv(length, 4096)):
                        j = i * 4096 + bx * 128 + tx
                        if j < length:
                            token = history[slot, j]
                            # Global IDs, before rank filtering. A reasoning or code
                            # span vetoes the rest of this request on both ranks.
                            if (token == 128821 or token == 9854 or token == 24313
                                    or token == 2054 or token == 26639 or token == 34939
                                    or token == 14479 or token == 18786):
                                T.atomic_or(veto[0], T.int32(1))
                            if token >= start and token < start + 64640:
                                col = token - start
                                if core_bitmap[col] == 0:
                                    T.atomic_or(bits[col >> 5], T.int32(1) << (col & 31))

    return fr_history


@tilelang.jit
def fr_pack_history():
    @T.prim_func
    def fr_pack_kernel(
        bits: T.Tensor((2020,), T.int32),
        tail: T.Tensor((2048,), T.int32),
    ):
        with T.Kernel(1, threads=256) as bx:
            pdl.chain()
            T.import_source(_PACK)
            sums = T.alloc_shared((8,), T.int32)
            T.call_extern(
                "handle", "fr_pack", T.address_of(bits[0]), T.address_of(tail[0]),
                T.address_of(sums[0]), T.get_thread_binding(),
            )

    return fr_pack_kernel
