# ROAR modifications for DeepSeek-V4.1-Flash-1214 TP2. See roar/NOTICE-ROAR.
# SPDX-License-Identifier: Apache-2.0
"""Deferred DSpark context for private, unsharded decode KV only."""
from dataclasses import dataclass

import torch


@dataclass
class Span:
    aux: list[torch.Tensor]
    positions: torch.Tensor
    groups: list[torch.Tensor]


class DeferredContext:
    def __init__(self):
        self.pending = {}
        self.dspark_kv_cursor = {}
        self.committed_len = {}

    def release(self, slot):
        self.pending.pop(slot, None)
        self.dspark_kv_cursor.pop(slot, None)
        self.committed_len.pop(slot, None)

    def eligible(self, spec, batch, aux, streamed, ced, restored):
        cfg = spec.vllm_config
        return (batch.num_reqs == 1 and not batch.has_prefill
                and not cfg.cache_config.enable_prefix_caching
                and getattr(cfg, "kv_transfer_config", None) is None
                and spec.block_tables.cp_size == 1
                and getattr(spec, "draft_cp_size", 1) == 1
                and not getattr(cfg.cache_config, "enable_extensible_kv_cache", False)
                and bool(aux) and not streamed and ced is None and not restored
                and all(x.ndim == 2 and len(x) >= batch.num_tokens for x in aux)
                and callable(getattr(spec.model, "combine_aux_hidden_states_into", None)))

    def room(self, spec, batch):
        k = int(batch.idx_mapping_np[0])
        limit = min(256, spec.max_num_tokens)
        return sum(len(x.positions) for x in self.pending.get(k, ())) + batch.num_tokens <= limit

    def save(self, spec, batch, aux, rejected):
        # The just-sampled bonus lacks target hidden states until next step.
        # Use target context coordinates, NOT total_len (includes that bonus).
        k, n = int(batch.idx_mapping_np[0]), batch.num_tokens
        start = batch.positions[0].clone()
        if k not in self.pending:
            self.dspark_kv_cursor[k] = start
            self.pending[k] = []
        else:
            torch._assert_async(start == self.committed_len[k], "W16 context gap")
        live = n - rejected[0].long()
        torch._assert_async((live >= 0) & (live <= n), "W16 rejected count")
        self.committed_len[k] = start + live
        # Preserve the native padding masks, including sink rejection of row 0.
        self.pending[k].append(Span([x[:n].clone() for x in aux],
            spec.context_positions[:n].clone(),
            [x[:n].clone() for x in spec._context_slot_mappings]))

    def drain(self, spec, batch, *, includes_current=False):
        """One eager projection for all lagged spans of each returning row.

        Re-gather physical blocks on the current step. An evicted page may have
        been recycled by another sequence. Never replay its old physical address.
        """
        if not self.pending:
            return
        for row, slot in enumerate(batch.idx_mapping_np[:batch.num_reqs]):
            k = int(slot)
            spans = self.pending.get(k)
            if not spans:
                continue
            if not includes_current:
                start = batch.positions[batch.query_start_loc[row].long().reshape(1)][0]
                torch._assert_async(start == self.committed_len[k], "W16 catchup gap")
            positions = torch.cat([x.positions for x in spans])
            aux = [torch.cat(parts) for parts in zip(*(x.aux for x in spans), strict=True)]
            slots = []
            for i, gid in enumerate(spec.draft_kv_cache_group_ids):
                old = torch.cat([x.groups[i] for x in spans])
                size = spec.block_tables.block_sizes[gid]
                table = spec.block_tables.input_block_tables[gid][row]
                blocks = table[(positions // size).clamp_max(len(table)-1)].long()
                physical = blocks * size + positions % size
                slots.append(torch.where((blocks > 0) & (old >= 0), physical, -1))
            layer_ids = spec._layer_group_idx
            mappings = slots[0] if layer_ids is None else [slots[i] for i in layer_ids]
            states = spec.hidden_states[:len(positions)]
            spec.model.combine_aux_hidden_states_into(aux, states)
            spec.model.precompute_and_store_context_kv(states, positions, mappings)
            self.dspark_kv_cursor[k] = self.committed_len[k]
            del self.pending[k]
