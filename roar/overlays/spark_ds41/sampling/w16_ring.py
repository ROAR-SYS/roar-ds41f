# ROAR modifications for DeepSeek-V4.1-Flash-1214 TP2. See roar/NOTICE-ROAR.
# SPDX-License-Identifier: Apache-2.0
"""Device-only phrase storage. Index values are absolute continuation offsets."""
import torch


def bucket(keys, mask):
    # Integer arithmetic stays below 2**63 for target token IDs.
    return ((keys[..., 0].long() * 1000003) ^ (keys[..., 1].long() * 9176)
            ^ (keys[..., 2].long() * 65537) ^ keys[..., 3].long()) & mask


def index(table, tokens, base=0):
    if len(tokens) > 4:
        ends = torch.arange(4, len(tokens), device=tokens.device) + base
        table.scatter_reduce_(0, bucket(tokens[:-1].unfold(0, 4, 1), len(table)-1),
                              ends.to(table.dtype), reduce="amax")


class PhraseRing:
    def __init__(self, device, rows, width, capacity=1 << 22, buckets=1 << 20):
        assert capacity >= 8 and not capacity & (capacity - 1)
        assert not buckets & (buckets - 1)
        self.tokens = torch.full((capacity,), -1, device=device, dtype=torch.int32)
        self.table = torch.full((buckets,), -1, device=device, dtype=torch.int64)
        self.local = torch.full((rows, 32768), -1, device=device, dtype=torch.int32)
        self.end = 0
        self.back = torch.arange(1, 257, device=device)
        self.cols = torch.arange(width, device=device)
        self.tail = torch.arange(width + 1, device=device)
        self.gram = torch.arange(-4, 0, device=device)

    def append(self, tokens):
        # One invalid separator prevents both backwards and forwards spill.
        n = min(len(tokens), len(self.tokens)-1)
        if not n:
            return
        tokens = tokens[-n:].to(torch.int32)
        pos = self.end & (len(self.tokens)-1)
        first = min(n, len(self.tokens)-pos)
        self.tokens[pos:pos+first].copy_(tokens[:first])
        self.tokens[:n-first].copy_(tokens[first:])
        index(self.table, tokens, self.end)
        self.end += n + 1
        self.tokens[(self.end-1) & (len(self.tokens)-1)] = -1

    def reset(self, slot, prompt):
        self.local[slot].fill_(-1)
        index(self.local[slot], prompt)

    def probe(self, ids, lengths, history, dense_run, dense_src):
        """Dense match wins at >=8. Hash collisions cause misses only."""
        s = ids.long().clamp_min(0)
        n = lengths[s].long()
        row = s[:, None]
        # Advance local index for the last accepted span, never the anchor itself.
        e = n[:, None] - 1 - self.tail
        keys = history[s[:, None, None], (e[..., None] + self.gram).clamp_min(0)]
        bi = bucket(keys, self.local.shape[1]-1) + row*self.local.shape[1]
        self.local.view(-1).scatter_reduce_(0, bi.flatten(),
            torch.where((e >= 4) & (ids[:, None] >= 0), e, -1).int().flatten(),
            reduce="amax")
        key = history[row, (n[:, None] + self.gram).clamp_min(0)]
        le = self.local[s, bucket(key, self.local.shape[1]-1)].long()
        ge = self.table[bucket(key, len(self.table)-1)]
        mask = len(self.tokens)-1
        qp = n[:, None]-self.back
        q = history[row, qp.clamp_min(0)]
        lp, gp = le[:, None]-self.back, ge[:, None]-self.back
        live = (qp >= 0) & (ids[:, None] >= 0) & (dense_run[:, None] < 8)
        local = live & (lp >= 0) & (le[:, None] < n[:, None])
        local &= q == history[row, lp.clamp_min(0)]
        glob = live & (gp >= max(0, self.end-len(self.tokens)))
        glob &= (q >= 0) & (q == self.tokens[gp & mask])
        lr = local.int().cumprod(1).sum(1)
        gr = glob.int().cumprod(1).sum(1)
        use_local = (lr >= 4) & (lr > dense_run)
        run = torch.where(use_local, lr, dense_run)
        src = torch.where(use_local, le, dense_src)
        pos = ge[:, None]+self.cols
        continuation = self.tokens[pos & mask]
        available = ((pos < self.end) & (continuation >= 0)).int().cumprod(1).sum(1)
        take = (run < 8) & (gr >= 4) & (gr > run) & (available > 0)
        loc = src[:, None] + self.cols
        local_ids = history[row, torch.minimum(loc.clamp_min(0), (n-1).clamp_min(0)[:, None])]
        return (torch.where(take, gr, run), torch.where(take, available, n-src),
                torch.where(take[:, None], continuation, local_ids), take, use_local)
