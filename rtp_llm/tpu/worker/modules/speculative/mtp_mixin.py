# -*- coding: utf-8 -*-
"""Reusable runner mixin for MTP speculative propose, commit, and async round dispatch."""
from __future__ import annotations

from typing import Any, Dict, Mapping, Optional

from rtp_llm.tpu.protocol import (
    MTP_INPUT_ACCEPTED_TOKENS,
    MTP_INPUT_DRAFT_BLOCK_TABLES,
    MTP_INPUT_DRAFT_KV_LENS,
    MTP_INPUT_NUM_TOKENS,
    MTP_INPUT_PAIRED_HIDDENS,
    MTP_INPUT_REQUEST_SLOTS,
    MTP_INPUT_SEED_HIDDENS,
    MTP_INPUT_SEED_TOKENS,
    MTP_INPUT_SKIP_WIRE_HIDDENS,
    TensorPayload,
)

__all__ = ["MtpRunnerMixin"]


def _mtp_mod() -> Any:
    from rtp_llm.tpu.worker.modules.speculative import mtp
    return mtp


class MtpRunnerMixin:
    """Reusable runner mixin for ``mtp_propose``, ``mtp_commit``, ``mtp_commit_and_propose``, and ``mtp_round_dispatch``."""

    _mtp_proposer: Any = None
    _mtp_disabled_exc_type: Any = NotImplementedError
    token_substitutor: Any = None

    def _require_mtp_proposer(self, what: str) -> Any:
        if self._mtp_proposer is None:
            raise self._mtp_disabled_exc_type(f"{what} disabled on {type(self).__name__}")
        return self._mtp_proposer

    def _mtp_seed_align_ref(self) -> Any:
        pool = self._mtp_proposer.pool
        if pool is None:
            return None
        cls_names = {c.__name__ for c in type(pool).__mro__}
        if "SpmdDraftKvPool" in cls_names:
            return pool.kv_pages
        if "RpaKVPool" in cls_names:
            return pool.layers[0] if pool.layers else None
        return None

    def _mtp_round_future_map_sharding(self) -> Any:
        return None

    def _wrap_mtp_inputs(self, inputs: Mapping[str, Any]) -> Dict[str, Any]:
        _mtp = _mtp_mod()
        raw = inputs.get(MTP_INPUT_PAIRED_HIDDENS)
        if raw is not None and _mtp._is_jax_array(raw):
            return {**inputs, MTP_INPUT_PAIRED_HIDDENS: _mtp.DevicePairedHiddens(raw)}
        return dict(inputs)

    def mtp_propose(self, inputs: Mapping[str, Any]) -> Dict[str, Any]:
        _mtp = _mtp_mod()
        prop_obj = self._require_mtp_proposer("mtp_propose")
        raw_s = inputs.get(MTP_INPUT_SEED_HIDDENS)
        if raw_s is not None and _mtp._is_jax_array(raw_s):
            seed_h = _mtp.align_array_to_ref(raw_s, self._mtp_seed_align_ref())
            pool = prop_obj.pool
            num_pages = None if pool is None else int(pool.num_pages)
            kv = _mtp.DraftKVState(
                [[int(b) for b in r] for r in inputs[MTP_INPUT_DRAFT_BLOCK_TABLES]],
                [int(x) for x in inputs[MTP_INPUT_DRAFT_KV_LENS]],
                seed_h,
                num_pages,
            )
            prop = prop_obj.propose([int(t) for t in inputs[MTP_INPUT_SEED_TOKENS]], kv, int(inputs[MTP_INPUT_NUM_TOKENS]))
            skip = bool(inputs.get(MTP_INPUT_SKIP_WIRE_HIDDENS, False))
            out: Dict[str, Any] = {
                "draft_tokens": _mtp._ids_to_rows(prop.draft_tokens),
                "kv_lens_after": [int(v) for v in prop.kv_lens_after],
            }
            if skip:
                out["wire_hiddens_skipped"] = True
            else:
                out["draft_hiddens"] = _mtp.mtp_hidden_to_wire(prop.step_hiddens)
            return out
        return _mtp.mtp_propose_from_payload(prop_obj, inputs)

    def mtp_commit(self, inputs: Mapping[str, Any]) -> Dict[str, Any]:
        _mtp = _mtp_mod()
        prop_obj = self._require_mtp_proposer("mtp_commit")
        return _mtp.mtp_commit_from_payload(prop_obj, self._wrap_mtp_inputs(inputs))

    def mtp_round_dispatch(self, inputs: Mapping[str, Any]) -> Any:
        from rtp_llm.tpu.worker.runtime import async_chain
        _mtp = _mtp_mod()

        prop_obj = self._require_mtp_proposer("mtp_round_dispatch")
        acc = [[int(t) for t in r] for r in inputs[MTP_INPUT_ACCEPTED_TOKENS]]
        tables = [[int(b) for b in r] for r in inputs[MTP_INPUT_DRAFT_BLOCK_TABLES]]
        kv_lens = [int(x) for x in inputs[MTP_INPUT_DRAFT_KV_LENS]]
        num_tokens = int(inputs[MTP_INPUT_NUM_TOKENS])
        raw_p = inputs[MTP_INPUT_PAIRED_HIDDENS]
        if type(raw_p) is _mtp.DevicePairedHiddens or _mtp._is_jax_array(raw_p):
            paired: Any = raw_p
        else:
            w = TensorPayload.from_wire(raw_p)
            w.validate()
            paired = _mtp.mtp_hidden_from_wire(w.data, list(w.shape))
        mm_kw = _mtp._resolve_commit_mm_kwargs(prop_obj, inputs, "commit_and_propose")
        eff_sync = bool(self._sync_debug) if "_sync_debug" in dir(self) else False
        spec_meta: Optional[async_chain.SpecStepMeta] = None
        dev_res = None if eff_sync else prop_obj.commit_and_propose_device(acc, paired, tables, kv_lens, num_tokens, **mm_kw)
        if dev_res is not None:
            res, first_dev, _, _ = dev_res
            spec_meta = async_chain.SpecStepMeta(first_dev=first_dev)
        else:
            res = prop_obj.commit_and_propose(acc, paired, tables, kv_lens, num_tokens, defer_ids=not eff_sync, **mm_kw)
        req_slots = inputs.get(MTP_INPUT_REQUEST_SLOTS)
        subst = self.token_substitutor
        if not eff_sync and req_slots is not None and subst is not None and subst.enabled and res.draft_ids_device is not None:
            import numpy as np

            sh = self._mtp_round_future_map_sharding()
            slots_np = np.asarray(req_slots, dtype=np.int32).reshape(-1)
            if sh is not None:
                import jax

                self.update_device_future_map(jax.device_put(slots_np, sh), res.draft_ids_device, sharding_or_device=sh)  # type: ignore[attr-defined]
            else:
                self.update_device_future_map(slots_np, res.draft_ids_device)  # type: ignore[attr-defined]
        skip = False if eff_sync else bool(inputs.get(MTP_INPUT_SKIP_WIRE_HIDDENS, True))
        rf = async_chain.SpecRoundFuture(
            draft_ids_device=res.draft_ids_device,
            kv_lens_after=res.kv_lens_after,
            hidden_lens=res.hidden_lens or [len(r) for r in acc],
            hiddens=res.hiddens,
            last_hidden=res.last_hidden,
            step_hiddens=res.step_hiddens,
            skip_wire_hiddens=skip,
            batch=len(acc),
        )
        return async_chain.SpecDispatchResult(
            round_future=rf,
            batch=len(acc),
            num_tokens=num_tokens,
            device_hidden=res.last_hidden,
            device_tokens=res.draft_ids_device,
            meta=spec_meta,
        )

    def mtp_commit_and_propose(self, inputs: Mapping[str, Any]) -> Dict[str, Any]:
        _mtp = _mtp_mod()
        prop_obj = self._require_mtp_proposer("mtp_commit_and_propose")
        if bool(inputs.get(MTP_INPUT_SKIP_WIRE_HIDDENS, False)):
            return self.mtp_round_dispatch(inputs).round_future.materialize()
        return _mtp.mtp_commit_and_propose_from_payload(prop_obj, self._wrap_mtp_inputs(inputs))
