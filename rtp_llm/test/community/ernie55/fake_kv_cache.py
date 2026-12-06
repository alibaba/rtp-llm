"""Fake framework ``KVCache`` + request plumbing for the ERNIE-5.5 paged path.

The real C++ ``KVCache`` has no Python constructor (the engine's cache
manager builds it), so the eager paged-path tests and the engine bring-up
replay use this stand-in: it hands out real ``LayerKVCache`` objects, mirrors
``OpaqueKVCacheSpec::entryCount`` (FULL pools: kernel_block / ratio entries;
rings: ``(1 + overlap) * ratio + gen_num_per_cycle`` rounded to even = 130),
pads every block stride, fills fresh blocks with NaN bytes and keeps only
the active tail blocks of the ring groups (older entries NULL, as the cache
manager does) so reads of unwritten / released slots fail.
Requests are driven through real ``PyModelInputs`` / ``PyAttentionInputs``
keyed by tag and ``Ernie55Model.forward``.
"""

import copy
from types import SimpleNamespace

import torch
import torch.nn.functional as F

H_TAGS = ("hca_kv", "hca_state", "swa_kv")
D_TAGS = ("d_kv", "ernie_indexer_kv")
FULL_RATIO = {"hca_kv": 128, "d_kv": 1, "ernie_indexer_kv": 1}
TPB = 256
GEN_NUM_PER_CYCLE = 1
STRIDE_PAD = 96  # bytes of per-block padding (exercises the strided view)


def _ring_entries(ratio=128, overlap=0, gen=GEN_NUM_PER_CYCLE):
    raw = (1 + overlap) * ratio + gen
    return (raw + 1) & ~1


class FakeKVCache:
    """Framework ``KVCache`` stand-in (see module docstring)."""

    def __init__(
        self,
        layer_tags,
        kv_itemsize,
        num_blocks,
        device,
        args,
        d_kv_entry_bytes=None,
        *,
        stride_pad=STRIDE_PAD,
        gen_num_per_cycle=GEN_NUM_PER_CYCLE,
        h_kv_entry_bytes=None,
        indexer_kv_entry_bytes=None,
    ):
        from rtp_llm.ops.compute_ops import LayerKVCache

        self._LayerKVCache = LayerKVCache
        self._layer_tags = [tuple(t) for t in layer_tags]
        self._stride_pad = int(stride_pad)
        self._gen = int(gen_num_per_cycle)
        d_latent = args.d_kv_lora_rank + args.d_qk_rope_head_dim
        h_bytes = (
            h_kv_entry_bytes
            if h_kv_entry_bytes is not None
            else args.h_head_dim * kv_itemsize
        )
        idx_bytes = (
            indexer_kv_entry_bytes
            if indexer_kv_entry_bytes is not None
            else args.index_head_dim + 4
        )
        self.entry_bytes = {
            "hca_kv": h_bytes,
            "swa_kv": h_bytes,
            "hca_state": 2 * args.h_head_dim * 4,
            "d_kv": (
                d_kv_entry_bytes
                if d_kv_entry_bytes is not None
                else d_latent * kv_itemsize
            ),
            "ernie_indexer_kv": idx_bytes,
        }
        self.eb = {}
        for tag in self.entry_bytes:
            if tag in FULL_RATIO:
                self.eb[tag] = TPB // FULL_RATIO[tag]
            else:
                self.eb[tag] = _ring_entries(gen=self._gen)
        self.pools = {}
        for layer, tags in enumerate(self._layer_tags):
            for tag in tags:
                stride = self.eb[tag] * self.entry_bytes[tag] + self._stride_pad
                self.pools[(layer, tag)] = torch.full(
                    (num_blocks, stride), 0xFF, dtype=torch.uint8, device=device
                )
        self.group_tags = sorted({t for tags in self._layer_tags for t in tags})
        self.layer_count = len(self._layer_tags)
        self._free = {
            tag: list(range(num_blocks - 1, 0, -1)) for tag in self.group_tags
        }

    def clone_deep(self):
        other = FakeKVCache.__new__(FakeKVCache)
        other._LayerKVCache = self._LayerKVCache
        other._layer_tags = list(self._layer_tags)
        other._stride_pad = self._stride_pad
        other._gen = self._gen
        other.entry_bytes = dict(self.entry_bytes)
        other.eb = dict(self.eb)
        other.pools = {k: v.clone() for k, v in self.pools.items()}
        other.group_tags = list(self.group_tags)
        other.layer_count = self.layer_count
        other._free = copy.deepcopy(self._free)
        return other

    # framework API -------------------------------------------------------
    def get_layer_cache(self, layer, tag):
        if (layer, tag) not in self.pools:
            raise RuntimeError(f"layer={layer} does not own tag={tag}")
        return self._LayerKVCache(self.pools[(layer, tag)], TPB, layer, tag)

    def get_layer_cache_groups(self, layer):
        return [self.get_layer_cache(layer, tag) for tag in self._layer_tags[layer]]

    def get_seq_size_per_block(self, tag):
        return TPB

    def get_kernel_seq_size_per_block(self, tag):
        return TPB

    def get_entries_per_block(self, tag):
        return self.eb[tag]

    # allocator -------------------------------------------------------------
    def alloc(self, tag):
        block = self._free[tag].pop()
        for (layer, t), pool in self.pools.items():
            if t == tag:
                pool[block].fill_(0xFF)  # NaN in bf16/fp32
        return block


# Ring groups keep only their tail blocks in the real cache manager
# (SWACacheManager::isActiveTailBlock): swa_kv uses the SWA default of 2,
# hca_state declares active_tail_blocks=1 (shared_chunk_state).  Older entries
# of the request's block table are NULL (0).
ACTIVE_TAIL_BLOCKS = {"swa_kv": 2, "hca_state": 1}


class FakeRequest:
    def __init__(self, cache):
        self.cache = cache
        self.tables = {tag: [] for tag in cache.group_tags}

    def ensure(self, n_tokens):
        """Allocate blocks covering ``n_tokens`` and NULL the ring blocks
        outside the active tail (cache-manager semantics)."""
        need = (n_tokens + TPB - 1) // TPB
        for tag, row in self.tables.items():
            while len(row) < need:
                row.append(self.cache.alloc(tag))
            tail = ACTIVE_TAIL_BLOCKS[tag] if tag in ACTIVE_TAIL_BLOCKS else None
            if tail is not None:
                for k in range(max(0, need - tail)):
                    row[k] = 0

    def share_prefix_from(self, other, n_blocks, fresh_tags=("hca_state",)):
        """Prefix-cache hit: reuse ``other``'s first blocks (fresh rings for
        ``fresh_tags`` — hca_state has enable_prefix_reuse=False)."""
        for tag in self.tables:
            if tag in fresh_tags:
                continue
            self.tables[tag] = list(other.tables[tag][:n_blocks])


def _inputs(reqs, input_ids, input_lengths, prefix_lengths, is_prefill, device):
    from rtp_llm.ops.compute_ops import PyAttentionInputs, PyModelInputs

    B = len(reqs)
    tags = reqs[0].cache.group_tags
    max_blocks = max(len(r.tables[t]) for r in reqs for t in tags)
    by_tag = {}
    il = torch.tensor(input_lengths, dtype=torch.int32)
    pl = torch.tensor(prefix_lengths, dtype=torch.int32)
    cu = torch.zeros(B + 1, dtype=torch.int32)
    cu[1:] = torch.cumsum(il, 0)
    for tag in tags:
        table = torch.zeros(B, max(max_blocks, 1), dtype=torch.int32)
        for b, r in enumerate(reqs):
            row = r.tables[tag]
            table[b, : len(row)] = torch.tensor(row, dtype=torch.int32)
        a = PyAttentionInputs()
        a.is_prefill = is_prefill
        a.input_lengths = il
        a.prefix_lengths = pl if is_prefill else torch.zeros(0, dtype=torch.int32)
        a.sequence_lengths = (
            torch.zeros(0, dtype=torch.int32) if is_prefill else pl.clone()
        )
        a.cu_seqlens = cu
        a.kv_cache_kernel_block_id_device = table.to(device)
        by_tag[tag] = a
    return PyModelInputs(input_ids=input_ids, attention_inputs=by_tag)


def _engine_forward(model, cache, inputs):
    """Run through Ernie55Model.forward (dispatch + PyModelInputs plumbing)."""
    from rtp_llm.models_py.model_desc.ernie55 import Ernie55Model

    fake_self = SimpleNamespace(
        kv_cache=cache,
        transformer=model,
        args=model.args,
        _capture_mtp_target_hidden=False,
        _cp_enabled=False,
        _last_cp_prefill_ctx=None,
        _mtp_target_hidden_states=None,
        _build_prepare_streams_fn=lambda _inputs: None,
    )
    return Ernie55Model.forward(fake_self, inputs).hidden_states


def prefill(model, cache, reqs, chunks, device):
    """``chunks``: per request ``(ids [L], prefix P)``."""
    lens, prefixes, ids = [], [], []
    for r, (chunk, P) in zip(reqs, chunks):
        r.ensure(P + chunk.numel())
        lens.append(int(chunk.numel()))
        prefixes.append(int(P))
        ids.append(chunk)
    inputs = _inputs(reqs, torch.cat(ids), lens, prefixes, True, device)
    return _engine_forward(model, cache, inputs)


def decode(model, cache, reqs, tokens, positions, device):
    for r, p in zip(reqs, positions):
        r.ensure(p + 1)
    inputs = _inputs(reqs, tokens, [1] * len(reqs), list(positions), False, device)
    return _engine_forward(model, cache, inputs)


def _logits(model, h):
    from rtp_llm.models_py.modules.ernie55.quant import multimax

    logits = F.linear(h, model.lm_head).float()
    if model.multimax_ranges is not None and model.multimax_ts is not None:
        logits = multimax(logits, model.multimax_ranges, model.multimax_ts)
    return logits


def _make_cache(model, device, num_blocks=48):
    tags = [H_TAGS if layer.is_h else D_TAGS for layer in model.layers]
    itemsize = model.embed.element_size()
    return FakeKVCache(tags, itemsize, num_blocks, device, model.args)


make_cache = _make_cache


def engine_logits(model, h):
    """Logits the way the engine forms them: FP32-accumulated LM-head GEMM on
    the BF16 hidden followed by ``Ernie55Model._apply_multimax`` inside
    ``forward_post_layers``."""
    from rtp_llm.models_py.modules.ernie55.quant import multimax

    try:
        w = model._engine_lm_head_f32
    except AttributeError:
        w = model.lm_head.float()
        model._engine_lm_head_f32 = w
    logits = torch.mm(h.float(), w.t())
    if model.multimax_ranges is not None and model.multimax_ts is not None:
        logits = multimax(logits, model.multimax_ranges, model.multimax_ts)
    return logits
