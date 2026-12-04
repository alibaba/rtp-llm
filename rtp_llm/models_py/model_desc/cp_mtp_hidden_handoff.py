from typing import Optional

import torch


class CpMtpHiddenHandoff:
    """Keep GLM's normalized rank-local output before C++ CP gathers last rows."""

    def initialize(self, init_resource) -> bool:
        initialized = super().initialize(init_resource)
        cp = getattr(self.parallelism_config, "prefill_cp_config", None)
        self._cp_mtp_handoff_enabled = bool(
            init_resource.is_speculative
            and not init_resource.is_decode_role
            and cp is not None
            and cp.is_enabled()
        )
        self._cp_mtp_hidden = None
        self._cp_mtp_last_hidden = None
        if self._cp_mtp_handoff_enabled:
            reference = next(iter(self.weight.global_weights.values()))
            # Publish capability during construction, without reserving a full
            # max-sequence buffer. Forward retains its own output tensor.
            self._cp_mtp_hidden = torch.empty(
                (0, int(self.config.hidden_size)),
                dtype=reference.dtype,
                device=reference.device,
            )
            self._cp_mtp_last_hidden = torch.empty(
                (0, int(self.config.hidden_size)),
                dtype=reference.dtype,
                device=reference.device,
            )
        return initialized

    def has_mtp_hidden_buffer(self) -> bool:
        return getattr(self, "_cp_mtp_handoff_enabled", False)

    def capture_cp_mtp_hidden(self, hidden: torch.Tensor) -> None:
        if self.has_mtp_hidden_buffer():
            self._cp_mtp_hidden = hidden

    def capture_cp_mtp_last_hidden(self, last_hidden: Optional[torch.Tensor]) -> None:
        if self.has_mtp_hidden_buffer():
            self._cp_mtp_last_hidden = last_hidden

    def slice_cp_mtp_last_hidden(self, num_requests: int) -> Optional[torch.Tensor]:
        if not self.has_mtp_hidden_buffer():
            return None
        try:
            last_hidden = self._cp_mtp_last_hidden
        except AttributeError:
            last_hidden = None
        if last_hidden is None:
            return None
        requested = int(num_requests)
        if requested < 0:
            return last_hidden
        if requested > last_hidden.shape[0]:
            raise RuntimeError(
                f"requested {requested} CP MTP last rows from {last_hidden.shape[0]} rows"
            )
        return last_hidden[:requested]

    def get_mtp_target_hidden_states(self, num_tokens: int) -> Optional[torch.Tensor]:
        if not self.has_mtp_hidden_buffer():
            return super().get_mtp_target_hidden_states(num_tokens)
        hidden = self._cp_mtp_hidden
        requested = int(num_tokens)
        if requested < 0:
            return hidden
        if requested > hidden.shape[0]:
            raise RuntimeError(
                f"requested {requested} CP MTP rows from {hidden.shape[0]} local rows"
            )
        return hidden[:requested]


class CpMtpLastHiddenHandoff(CpMtpHiddenHandoff):
    """Variant exposing ``get_mtp_last_hidden_states`` for models that gather per-request last rows."""

    def get_mtp_last_hidden_states(self, num_requests: int) -> Optional[torch.Tensor]:
        if not self.has_mtp_hidden_buffer():
            try:
                parent_getter = super().get_mtp_last_hidden_states
            except AttributeError:
                return None
            if callable(parent_getter):
                return parent_getter(num_requests)
            return None
        return self.slice_cp_mtp_last_hidden(num_requests)
