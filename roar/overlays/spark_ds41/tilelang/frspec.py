# ROAR modifications for DeepSeek-V4.1-Flash-1214 TP2. See roar/NOTICE-ROAR.
# SPDX-License-Identifier: Apache-2.0
"""One DSpark drafter and copy matcher per TP worker, on the model stream."""
import hashlib
import io
import os
from pathlib import Path

import numpy as np
import tilelang.language as T
import torch

from . import prepare, vocab
from .frspec_history import fr_mark, fr_pack_history
from .frspec_kernels import fr_q8_screen, fr_bf16_markov, fr_packed_markov, fr_compact

N = 64640
DYNAMIC = 2048
ORDER_SHA256 = "d55a0412380148530e777c5dda7b9d3648e0cb1dbed23fe1723860a9aedc48d8"
_current = None


def load_core(path, rank, count):
    if rank not in (0, 1) or not 32 <= count <= N - DYNAMIC:
        raise ValueError("invalid TP rank or FR-Spec core size")
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != ORDER_SHA256:
        raise ValueError("FR-Spec order checksum mismatch")
    with np.load(io.BytesIO(raw), allow_pickle=False) as z:
        order = z["order"]
    if (order.shape != (2, N) or order.dtype != np.int32
            or not np.all(np.sort(order, axis=1) == np.arange(N))):
        raise ValueError("expected two int32 shard-local permutations")
    padded = (count + 31) // 32 * 32
    cols = np.full(padded + DYNAMIC, N, np.int32)
    cols[:count] = order[rank, :count]
    bitmap = np.zeros(N, np.int32)
    bitmap[cols[:count]] = 1
    return cols, bitmap


class Compact:
    def __init__(self, start, count, path, steps):
        if start not in (0, N) or not 1 <= steps <= 16:
            raise ValueError("unexpected FR-Spec start or draft length")
        self.start = start
        self.host_cols, self.host_bitmap = load_core(path, start // N, count)
        self.capacity = len(self.host_cols)
        self.core = self.capacity - DYNAMIC
        self.tiles = self.capacity // 32
        self.max_rows = max(16, 4 * steps)

    def calls(self, head, w2):
        if (head.weight.shape[0] != N or head.packed_bf16_in_features != 5120
                or w2.weight.shape[0] != N or w2.weight.device != head.weight.device
                or head.tilelang_vocab_dtype != w2.tilelang_vocab_dtype
                or head.tilelang_vocab_dtype not in (torch.float32, torch.bfloat16)):
            raise ValueError("expected matching 1214 TP2 projection heads")
        p = self.capacity
        dtype = vocab._OUT[head.tilelang_vocab_dtype]
        if hasattr(w2, "packed_bf16_exponent_base"):
            if w2.packed_bf16_in_features != 256 or w2.weight.dtype != torch.uint8:
                raise ValueError("expected 256-wide packed W2")
            proj = prepare.call(fr_packed_markov, N, p, 256,
                                w2.packed_bf16_exponent_base, out_dtype=dtype)
        else:
            if w2.weight.shape[1] != 256 or w2.weight.dtype != torch.bfloat16:
                raise ValueError("expected 256-wide BF16 W2")
            proj = prepare.call(fr_bf16_markov, N, p, 256, out_dtype=dtype)
        return [
            prepare.call(fr_mark, self.start),
            prepare.call(fr_pack_history),
            prepare.call(fr_q8_screen, N, p, 5120, self.core, False, out_dtype=dtype),
            prepare.call(fr_q8_screen, N, p, 5120, self.core, True,
                         num_stages=1, out_dtype=dtype),
            proj,
            prepare.call(vocab.row_thresholds_kernel, N, 5120, head.packed_bf16_exponent_base,
                         has_bias=True, packed_tiles=self.tiles, out_dtype=dtype),
            prepare.call(fr_compact, N, p),
        ]

    @torch.no_grad()
    def bind(self, head, w2):
        (self.mark, self.pack, self.screen, self.rescue, self.markov,
         self.threshold, self.compact) = [
            fn(*args, **kwargs) for fn, args, kwargs in self.calls(head, w2)
        ]
        device = head.weight.device
        self.cols = torch.tensor(self.host_cols, device=device)
        self.core_to_shard_col = self.cols[:self.core]
        self.tail = self.cols[self.core:]
        self.core_bitmap = torch.tensor(self.host_bitmap, device=device)
        self.bits = torch.zeros(N // 32, dtype=torch.int32, device=device)
        self.veto = torch.zeros(1, dtype=torch.int32, device=device)
        self.host_veto = torch.empty(1, dtype=torch.int32, pin_memory=device.type == "cuda")
        # Padded slots point at N and never store scores. Gather a valid dummy row.
        gather = self.core_to_shard_col.clamp_max(N - 1)
        q, scale, bound, _ = vocab._ensure_screen_weights(head)
        self.W_q_core = q.index_select(0, gather)
        self.row_scale_core = scale.index_select(0, gather)
        self.row_bound_core = bound.index_select(0, gather)
        # Pin C1..C4 addresses before graph capture. Verification never uses this base.
        vocab._vocab_screen_base_buffers(head, self.max_rows, N, N // 32, device)
        vocab._vocab_markov_bias_buf(head, 16, N, device)
        refine = getattr(head, "_tilelang_vocab_refine_num_tiles", {}).get(16)
        for tiles in (N // 32, self.tiles):
            vocab._vocab_screen_buffers(head, 16, N, tiles, 4, device,
                                        scratch_pairs=True, refine_num_tiles=refine)

    def clear_tail(self):
        self.tail.fill_(N)

    def reset(self, ids, lengths, history):
        self.bits.zero_()
        if 1 <= ids.shape[0] <= 4:
            self.veto.zero_()
            self.mark(ids, lengths, history, self.core_bitmap, self.bits, self.veto)
            self.pack(self.bits, self.tail)
        else:
            self.clear_tail()

    def base(self, head, x):
        rows = x.shape[0]
        if x.shape[1] != 5120 or not 1 <= rows <= self.max_rows:
            raise ValueError("invalid FR-Spec base shape")
        x = x.contiguous()
        u, norms, values, indices, maxima, active, cuts = vocab._vocab_screen_base_buffers(
            head, rows, N, N // 32, x.device
        )
        head.tilelang_vocab_greedy[16][0](x, norms, active, cuts)
        u.fill_(-1e30)
        values.fill_(-1e30)
        indices.fill_(2147483647)
        args = (norms, cuts, values, indices, maxima, u, N, self.cols)
        self.screen(x, self.W_q_core, self.row_scale_core, self.row_bound_core, *args)
        q, scale, bound, _ = vocab._ensure_screen_weights(head)
        self.rescue(x, q, scale, bound, *args)
        # Independent compact CTAs share original tiles. Reduce *after* both
        # scatters to avoid racing writes. Per-step Markov uses its own maxima.
        torch.amax(u.view(rows, N // 32, 32), dim=2, out=maxima)
        return u, norms


def declare(owner, steps):
    global _current
    if _current is not None:
        if _current is getattr(owner, "_frspec", None):
            return _current
        raise RuntimeError("FR-Spec supports one DSpark drafter per worker")
    start, size = owner.draft_vocab_shard
    if size != N or os.getenv("ROAR_W16_TILES", "0") != "0":
        raise ValueError("need the original TP2 heads without W2-Pure masking")
    rank = start // N
    count = int(os.getenv(f"ROAR_W16_CORE_TOKENS_R{rank}", "18432"))
    if count != 18432:
        raise ValueError("Wave 17 requires balanced cores")
    state = Compact(start, count, os.environ["ROAR_W16_FRSPEC_ORDER"], steps)
    head, w2 = owner.lm_head, owner.model.markov_head.markov_w2
    prepare.declare(lambda: state.calls(head, w2), bind=lambda: state.bind(head, w2))
    _current = state
    return state


def update_history(ids, lengths, history):
    if _current is None:
        raise RuntimeError("compact mode requires a prepared DSpark drafter")
    _current.reset(ids, lengths, history)
    # Outside capture only. Synchronous scalar read, no tensor allocation.
    _current.host_veto.copy_(_current.veto)
    return _current.host_veto.item() == 0
