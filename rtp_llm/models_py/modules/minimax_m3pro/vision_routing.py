"""MiniMax-M4 visual expert choice over complete request-local spans."""

from dataclasses import dataclass
from itertools import accumulate

import torch


@dataclass(frozen=True)
class VisualRoutingPlan:
    span_lengths: tuple[int, ...]
    local_rows: torch.Tensor
    visual_rows: torch.Tensor
    cp_size: int

    def gates(self, logits, top_k, routed_scaling_factor):
        visual_logits = logits.new_zeros((sum(self.span_lengths), logits.shape[1]))
        visual_logits.index_copy_(0, self.visual_rows, logits[self.local_rows])
        if self.cp_size > 1:
            from rtp_llm.models_py.distributed.collective_torch import Group, all_reduce

            # Each visual row has exactly one CP owner. The collective restores
            # only visual logits, in absolute position order within each span.
            visual_logits = all_reduce(visual_logits, Group.TP)
        gates = torch.cat(
            [
                route_visual_block(block, top_k, routed_scaling_factor)
                for block in visual_logits.split(self.span_lengths)
            ]
        )
        return gates[self.visual_rows]


def _maximal_spans(feature_spans):
    spans = []
    for request, start, end in sorted(feature_spans):
        if request < 0 or start < 0 or end <= start:
            raise ValueError("invalid M4 visual feature span")
        if spans and spans[-1][0] == request and spans[-1][2] >= start:
            previous_start, previous_end = spans[-1][1:]
            spans[-1] = (request, previous_start, max(previous_end, end))
        else:
            spans.append((request, start, end))
    return spans


def build_visual_routing_plan(
    feature_spans, input_lengths, prefix_lengths, local_rows, device, cp_context=None
):
    """Map position-ordered visual rows to this rank's original MoE rows."""
    if feature_spans is None or not feature_spans.numel():
        return None
    spans = _maximal_spans(feature_spans.tolist())
    lengths = []
    ranges = []
    starts = list(accumulate(input_lengths, initial=0))
    for request, start, end in spans:
        if request >= len(input_lengths):
            raise ValueError("M4 visual span has an invalid request index")
        prefix = prefix_lengths[request]
        if start < prefix or end > prefix + input_lengths[request]:
            raise ValueError("M4 expert choice requires the entire maximal visual span")
        first = starts[request] + start - prefix
        lengths.append(end - start)
        ranges.append(torch.arange(first, first + end - start, device=device))
    global_rows = torch.cat(ranges)
    if cp_context is None:
        if starts[-1] != local_rows:
            raise ValueError("M4 visual routing requires prefill-only token rows")
        return VisualRoutingPlan(
            tuple(lengths),
            global_rows,
            torch.arange(global_rows.numel(), device=device),
            1,
        )

    gathered_rows = cp_context.unpad_restore.index_select(0, global_rows)
    owner, local = gathered_rows // local_rows, gathered_rows % local_rows
    visual = (owner == cp_context.cp_rank).nonzero(as_tuple=True)[0]
    return VisualRoutingPlan(tuple(lengths), local[visual], visual, cp_context.cp_size)


def route_visual_block(logits, top_k, routed_scaling_factor):
    rows, experts = logits.shape
    capacity = min((top_k * rows + experts - 1) // experts, rows)
    affinities = logits.float().sigmoid()
    # Break affinity ties by ascending absolute position on every CP rank.
    selected = affinities.argsort(dim=0, descending=True, stable=True)[:capacity]
    gates = torch.zeros_like(affinities).scatter_(
        0, selected, affinities.gather(0, selected)
    )
    totals = gates.sum(dim=1, keepdim=True)
    return gates / torch.where(totals > 0, totals, 1.0) * routed_scaling_factor


def pack_visual_routes(gates, top_k):
    """Pack all selected routes into width-top_k rows for the NVFP4 executor."""
    ids = gates.argsort(dim=1, descending=True, stable=True)
    weights = gates.gather(1, ids)
    ids.masked_fill_(weights == 0, -1)
    ids = ids.reshape(gates.shape[0], gates.shape[1] // top_k, top_k)
    weights = weights.reshape_as(ids)
    overflow_rows, overflow_slots = weights[:, 1:, 0].nonzero(as_tuple=True)
    return (
        ids[:, 0],
        weights[:, 0],
        overflow_rows,
        ids[overflow_rows, overflow_slots + 1],
        weights[overflow_rows, overflow_slots + 1],
    )
