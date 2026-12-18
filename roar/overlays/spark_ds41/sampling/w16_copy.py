# ROAR modifications for DeepSeek-V4.1-Flash-1214 TP2. See roar/NOTICE-ROAR.
# SPDX-License-Identifier: Apache-2.0
"""W16 companion to stock copy_match / copy_alloc. Only draft buffers change."""
import os
import torch

from .w16_ring import PhraseRing


def tiers(run, distance, cap, after, estimate):
    weak = run < 8
    limit = torch.where(weak, 3, torch.where(run < 10, 6, cap))
    offered = torch.where(run >= 4, torch.minimum(limit, distance), 0)
    planned = torch.where(run < 10, offered, torch.minimum(after, distance))
    ceiling = torch.where(weak, .45, torch.where(run < 10, .72,
                          torch.where(run < 16, .86, .95)))
    return offered, planned, torch.minimum(estimate, ceiling)


def choose(q, offered, run, conf):
    ds = conf.float().cumprod(1)
    # Copy q is a conditional probability. Adaptive verification performs
    # the cumulative product itself. Never expand a weak offer past DS width.
    weak = run < 8
    offered = torch.where(weak, torch.minimum(offered, (ds >= .15).sum(1)), offered)
    value = q * (1 - q.pow(offered)) / (1 - q)
    return (offered > 0) & (value >= ds.sum(1)), offered


class SuffixSkip:
    def __init__(self, owner, device):
        self.mode = os.getenv("ROAR_W16_COPYSKIP_MODE", "head_skip")
        if self.mode not in ("off", "head_skip", "full_skip"):
            raise ValueError("invalid ROAR_W16_COPYSKIP_MODE")
        from vllm.distributed import get_tp_group

        self._tp = get_tp_group()
        # One packed row per rank. TP2 exchanges one 16-byte BF16 vector
        # per peer, with no padding rows and no integer strided JIT key.
        self._ballot = torch.empty((self._tp.world_size, 8), dtype=torch.bfloat16,
                                   device=device)
        if self._ballot.data_ptr() % 16:
            raise RuntimeError("W16 TP ballot must be 16-byte aligned")
        self.ring = PhraseRing(device, owner.req_states.max_num_reqs, owner.lookahead)
        self.skip = False

    def vote_calls(self):
        if self.mode == "off" or self._tp.world_size == 1:
            return []
        from spark_ds41.tilelang import collectives, prepare

        world = self._tp.world_size
        if world > collectives.MAX_RANK_ORDER_WORLD:
            return []
        return [prepare.call(collectives.rank_order_sum_kernel, world)]

    def prepare(self, owner, ids, match):
        n = len(ids)
        states = owner.req_states
        run = owner.sources[:n].amax(1) >> 32
        run, distance, self.tokens, glob, extra = self.ring.probe(
            match, states.total_len.gpu, states.all_token_ids.gpu,
            run, owner.chosen[:n, 0].long())
        self.run = run
        # Preserve stock doubling for dense copies. New index hits start at
        # initial width. Never store an absolute ring offset in a local cursor.
        cap = torch.where(glob | extra, min(owner.initial, owner.lookahead),
                          owner.chosen[:n, 1].long())
        after = torch.where(glob | extra, min(2*owner.initial, owner.lookahead),
                            owner.chosen[:n, 2].long())
        self.offered, self.after, self.q = tiers(
            run, distance, cap, after, owner.estimates[:n])
        self.offered = torch.where(ids >= 0, self.offered, 0)
        self.after = torch.where(ids >= 0, self.after, 0)
        self._write_state(owner, ids, 1, self.offered)
        owner.alloc[:n].copy_(self.after.clamp_min(owner.num_draft_steps))
        self.skip = False

    @staticmethod
    def _write_state(owner, ids, col, values):
        # Redirect masked rows into a scratch element, never slot -1.
        state = owner.int_state[:, col]
        scratch = torch.cat((state, state.new_zeros(1)))
        scratch.scatter_(0, torch.where(ids >= 0, ids, len(state)).long(), values.int())
        state.copy_(scratch[:-1])

    def vote(self, spec, batch):
        self.skip = False
        if (self.mode == "off" or self._tp.world_size > 8
                or batch.num_reqs != 1 or batch.has_prefill
                or not getattr(spec, "w16_can_skip", lambda: False)()
                or spec.dp_size != 1 or spec.pcp_manager is not None
                or spec.draft_logits is not None or spec.draft_token_confidence_probs is None
                or spec.vllm_config.parallel_config.pipeline_parallel_size != 1
                or torch.cuda.is_current_stream_capturing()):
            return False
        yes = (self.run >= 10) & (self.offered >= 5) & (self.q >= .80)
        if self._tp.world_size == 1:
            self.skip = bool(yes.item())
        else:
            # Broadcast and convert the device predicate without a host read.
            self._ballot.copy_(yes.reshape(()))
            out = self._tp.all_reduce(self._ballot)
            self.skip = int(out[0, 0].item()) == self._tp.world_size
        return self.skip

    def apply(self, owner, ids, drafts, conf):
        n, k = len(ids), owner.num_draft_steps
        out, probs, plan = owner.drafts[:n], owner.confidences[:n], owner.planned[:n]
        offer, after = self.offered, self.after
        if self.skip:
            # Do not read stale DSpark tensors at all.
            use = torch.ones_like(offer, dtype=torch.bool)
        else:
            use, offer = choose(self.q, offer, self.run, conf[:n, :k])
            after = torch.where(self.run < 8, offer, after)
        slot = ids.long().clamp_min(0)
        self._write_state(owner, ids, 0, torch.where(use, owner.int_state[slot, 0], 0))
        self._write_state(owner, ids, 1, torch.where(use, offer, 0))
        active = self.ring.cols < offer[:, None]
        out.copy_(torch.where(active, self.tokens, -1))
        probs.copy_(torch.where(active, self.q[:, None], 0.))
        plan.copy_(torch.where(self.ring.cols < after[:, None], self.q[:, None], 0.))
        if not self.skip:
            for buf, fallback in ((out, drafts), (probs, conf), (plan, conf)):
                width = min(k, fallback.shape[1])
                buf[:, :width].copy_(torch.where(use[:, None], buf[:, :width], fallback[:n, :width]))
                buf[:, width:].masked_fill_(~use[:, None], -1 if buf is out else 0)
        return out, probs, plan
