from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple, Union

from pydantic import ConfigDict, StrictFloat, StrictInt, TypeAdapter, ValidationError

from rtp_llm.config.exceptions import ExceptionType, FtRuntimeException
from rtp_llm.config.thinking_mode import INT32_MAX

if TYPE_CHECKING:
    from rtp_llm.config.generate_config import GenerateConfig

INT64_MAX, MAX_TOP_LOGPROBS, MAX_PROMPT_LOGITS_TOP_K = 9223372036854775807, 20, 1024
_S_INT = TypeAdapter(StrictInt)
_S_NUM = TypeAdapter(Union[StrictInt, StrictFloat])
_S_LIST = TypeAdapter(List[Any], config=ConfigDict(strict=True))
_SEED_MSG = f"'seed' must be Integer in [0, {INT64_MAX}]"

_FLOAT_RULES: Dict[str, Tuple[float, Optional[float], bool, str]] = {
    "temperature": (0.0, 2.0, True, "Temperature should be in [0.0, 2.0]"),
    "top_p": (0.0, 1.0, True, "[0.0, 1.0]"),
    "presence_penalty": (-2.0, 2.0, True, "[-2.0, 2.0]"),
    "frequency_penalty": (-2.0, 2.0, True, "[-2.0, 2.0]"),
    "repetition_penalty": (0.0, None, False, "(0.0, +inf)"),
}
_INT_RULES: Dict[str, Tuple[Optional[int], Optional[int], str]] = {
    "top_k": (0, None, ">= 0"),
    "seed": (0, INT64_MAX, _SEED_MSG),
    "max_tokens": (1, None, "[1, +inf)"),
    "max_completion_tokens": (1, 131072, "[1, 131072]"),
    "n": (1, None, ">= 1"),
}


def _strict(adapter, value):
    try:
        return adapter.validate_python(value)
    except ValidationError:
        return None


def _fr(v, lo, inc, err, terr, hi=None):
    if v is None:
        return None
    if (num := _strict(_S_NUM, v)) is None:
        raise ValueError(terr)
    try:
        fv = float(num)
    except OverflowError:
        fv = math.inf
    lo_bad = lo is not None and (fv < lo if inc else fv <= lo)
    if not math.isfinite(fv) or lo_bad or (hi is not None and fv > hi):
        raise ValueError(err)
    return v


def _ir(v, lo, hi, err, terr):
    if v is None:
        return None
    if (iv := _strict(_S_INT, v)) is None:
        raise ValueError(terr)
    if (lo is not None and iv < lo) or (hi is not None and iv > hi):
        raise ValueError(err)
    return iv


def _each(value, fn):
    if value is not None:
        items = _strict(_S_LIST, value)
        for item in items if items is not None else (value,):
            fn(item)


class GenerateConfigNormalizer:
    """Shared security validation and parameter normalization for GenerateConfig."""

    @staticmethod
    def reject_bool(value: Any, *, type_error_message: str) -> Any:
        if value is True or value is False:
            raise ValueError(type_error_message)
        return value

    @classmethod
    def validate_float_field(cls, field: str, v: Optional[float]) -> Optional[float]:
        lo, hi, inc, rng = _FLOAT_RULES[field]
        msg = rng if rng.startswith("Temp") else f"Range of {field} should be {rng}"
        return _fr(v, lo, inc, msg, f"'{field}' must be Float", hi)

    @classmethod
    def validate_int_field(cls, field: str, v: Optional[int]) -> Optional[int]:
        lo, hi, rng = _INT_RULES["seed" if field == "random_seed" else field]
        msg = rng if rng.startswith("'") else f"Range of {field} should be {rng}"
        terr = rng if rng.startswith("'") else f"'{field}' must be Integer"
        return _ir(v, lo, hi, msg, terr)

    @classmethod
    def validate_top_logprobs(
        cls,
        value: Optional[int],
        *,
        logprobs_enabled: Optional[bool] = None,
        require_logprobs_enabled: bool = True,
    ) -> Optional[int]:
        e = f"top_logprobs must be between 0 and {MAX_TOP_LOGPROBS}"
        t = f"top_logprobs must be an integer between 0 and {MAX_TOP_LOGPROBS}"
        iv = _ir(value, 0, MAX_TOP_LOGPROBS, e, t)
        if iv is not None and require_logprobs_enabled and logprobs_enabled is not True:
            raise ValueError("top_logprobs requires logprobs=true")
        return iv

    @classmethod
    def validate_prompt_logprobs(cls, value: Optional[int]) -> Optional[int]:
        e = f"prompt_logprobs must be in [1, {MAX_PROMPT_LOGITS_TOP_K}], got {value}"
        t = f"prompt_logprobs must be an integer in [1, {MAX_PROMPT_LOGITS_TOP_K}], got {value}"
        return _ir(value, 1, MAX_PROMPT_LOGITS_TOP_K, e, t)

    @classmethod
    def validate_stop_token_id(cls, value: int) -> int:
        if (iv := _strict(_S_INT, value)) is None:
            raise ValueError(f"stop token id must be an integer in [0, {INT32_MAX}]")
        if not 0 <= iv <= INT32_MAX:
            op, b = (">=", 0) if iv < 0 else ("<=", INT32_MAX)
            raise ValueError(f"stop token id must be {op} {b}, got {value}")
        return iv

    @classmethod
    def has_non_default_penalty(cls, c: GenerateConfig) -> bool:
        for val, d in (
            (c.repetition_penalty, 1.0),
            (c.presence_penalty, 0.0),
            (c.frequency_penalty, 0.0),
            (c.no_repeat_ngram_size, 0),
        ):
            if val is not None:
                items = _strict(_S_LIST, val)
                if any(x != d for x in items) if items is not None else val != d:
                    return True
        return False

    @staticmethod
    def normalize_thinking_budget(budget: int) -> int:
        return INT32_MAX if budget < 0 else min(budget, INT32_MAX)

    @classmethod
    def clamp_top_k(cls, c: GenerateConfig) -> None:
        def cap(x):
            return INT32_MAX if (iv := _strict(_S_INT, x)) and iv > INT32_MAX else x

        items = _strict(_S_LIST, c.top_k)
        c.top_k = [cap(x) for x in items] if items is not None else cap(c.top_k)

    @classmethod
    def clamp_max_new_tokens(
        cls, c: GenerateConfig, *, max_seq_len: Optional[int], prompt_len: int
    ) -> None:
        n = _strict(_S_INT, c.max_new_tokens)
        if n is None or n <= 0:
            return
        n = min(n, INT32_MAX)
        if max_seq_len and max_seq_len > 0 and 0 <= prompt_len < max_seq_len:
            n = min(n, max_seq_len - prompt_len)
        c.max_new_tokens = n

    @classmethod
    def normalize_greedy_sampling(
        cls,
        c: GenerateConfig,
        *,
        explicit_do_sample: bool = False,
        explicit_top_k: bool = False,
    ) -> None:
        from rtp_llm.config.generate_config import ReturnAllProbsMode

        t = _strict(_S_NUM, c.temperature)
        nseq = _strict(_S_INT, c.num_return_sequences)
        if t is None or t != 0.0 or explicit_do_sample or c.return_logprobs:
            return
        if c.return_all_probs != ReturnAllProbsMode.NONE or c.return_prompt_logits:
            return
        if nseq is None or nseq > 1 or c.has_num_beams():
            return
        if not cls.has_non_default_penalty(c):
            c.do_sample = False
        if not explicit_top_k:
            c.top_k = 1

    @classmethod
    def validate_sampling_and_limits(cls, c: GenerateConfig) -> None:
        def vf(k, v):
            _each(v, lambda x: cls.validate_float_field(k, x))

        def vi32(k, v):
            m = f"'{k}' must be Integer in [0, {INT32_MAX}]"
            _each(v, lambda x: _ir(x, 0, INT32_MAX, m, m))

        try:
            vf("temperature", c.temperature)
            vf("top_p", c.top_p)
            vf("presence_penalty", c.presence_penalty)
            vf("frequency_penalty", c.frequency_penalty)
            vf("repetition_penalty", c.repetition_penalty)
            _each(c.top_k, lambda x: cls.validate_int_field("top_k", x))
            _each(c.random_seed, lambda x: cls.validate_int_field("random_seed", x))
            for n, v in (("top_p_decay", c.top_p_decay), ("top_p_min", c.top_p_min)):
                e, t = f"'{n}' must be finite and >= 0", f"'{n}' must be Float"
                _each(v, lambda x, a=e, b=t: _fr(x, 0.0, True, a, b))
            vi32("max_new_tokens", c.max_new_tokens)
            vi32("min_new_tokens", c.min_new_tokens)
            vi32("num_beams", c.num_beams)
            vi32("variable_num_beams", c.variable_num_beams)
            vi32("num_return_sequences", c.num_return_sequences)
            vi32("no_repeat_ngram_size", c.no_repeat_ngram_size)
            vi32("top_p_reset_ids", c.top_p_reset_ids)
            vi32("combo_token_size", c.combo_token_size)
            vi32("max_thinking_tokens", c.max_thinking_tokens)
            cls.validate_top_logprobs(c.top_logprobs, require_logprobs_enabled=False)
            if c.return_prompt_logits:
                cls.validate_prompt_logprobs(c.prompt_logits_top_k)
            for seq in _strict(_S_LIST, c.stop_words_list) or ():
                for tid in _strict(_S_LIST, seq) or ():
                    cls.validate_stop_token_id(tid)
        except ValueError as e:
            raise FtRuntimeException(ExceptionType.ERROR_INPUT_FORMAT_ERROR, str(e))

    @classmethod
    def normalize(
        cls,
        cfg: GenerateConfig,
        *,
        max_seq_len: Optional[int] = None,
        prompt_len: int = 0,
        explicit_do_sample: bool = False,
        explicit_top_k: bool = False,
    ) -> GenerateConfig:
        cls.clamp_top_k(cfg)
        cls.clamp_max_new_tokens(cfg, max_seq_len=max_seq_len, prompt_len=prompt_len)
        cls.normalize_greedy_sampling(
            cfg, explicit_do_sample=explicit_do_sample, explicit_top_k=explicit_top_k
        )
        cls.validate_sampling_and_limits(cfg)
        return cfg
