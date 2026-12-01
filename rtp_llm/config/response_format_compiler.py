import copy
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Sequence, Tuple, Union

from rtp_llm.config.exceptions import ExceptionType, FtRuntimeException
from rtp_llm.config.grammar_constraint import GRAMMAR_FIELD_NAMES, GrammarConstraint
from rtp_llm.config.response_format import ResponseFormat, normalize_think_tag

if TYPE_CHECKING:
    from rtp_llm.config.generate_config import ThinkingMode


def _is_token_format(node: Any) -> bool:
    return isinstance(node, dict) and node.get("type") == "token"


def _encode_think_tag(tokenizer: Any, text: str) -> List[int]:
    if tokenizer is None or not text:
        return []
    encode = getattr(tokenizer, "encode", None)
    if not callable(encode):
        return []
    try:
        token_ids = encode(text, add_special_tokens=False)
    except TypeError:
        try:
            token_ids = encode(text)
        except Exception:
            return []
    except (KeyError, ValueError):
        return []
    if not isinstance(token_ids, (list, tuple)):
        return []
    result: List[int] = []
    for tid in token_ids:
        if isinstance(tid, bool) or not isinstance(tid, int):
            return []
        result.append(tid)
    return result


@dataclass(frozen=True)
class ReasoningFormat:
    """Resolved model/frontend syntax for the reasoning section."""

    tag_begin: Union[str, List[str], Dict[str, Any]]
    tag_end: Union[str, List[str], Dict[str, Any]]
    suffix: str = ""
    no_think_excludes: Tuple[str, ...] = ()
    begin_token_ids: Tuple[int, ...] = ()

    @classmethod
    def from_generate_env_config(
        cls,
        generate_env_config: Any,
        *,
        end_think_token_ids: Optional[Sequence[int]] = None,
        tokenizer: Any = None,
    ) -> "ReasoningFormat":
        raw_end_tag = generate_env_config.think_end_tag
        normalized_end_tag = (
            normalize_think_tag(str(raw_end_tag)) if raw_end_tag is not None else ""
        )
        raw_token_id = generate_env_config.think_end_token_id
        token_id = -1 if raw_token_id is None else int(raw_token_id)
        if token_id != -1:
            return cls(
                tag_begin="",
                tag_end={"type": "token", "token": token_id},
                no_think_excludes=(normalized_end_tag,) if normalized_end_tag else (),
            )

        if raw_end_tag is None:
            raise FtRuntimeException(
                ExceptionType.ERROR_INPUT_FORMAT_ERROR,
                "think_end_tag is required when think_end_token_id is not set",
            )

        resolved_ids = (
            [int(tid) for tid in end_think_token_ids]
            if end_think_token_ids
            else _encode_think_tag(tokenizer, normalized_end_tag)
        )
        if len(resolved_ids) == 1:
            return cls(
                tag_begin="",
                tag_end={"type": "token", "token": resolved_ids[0]},
                no_think_excludes=(normalized_end_tag,) if normalized_end_tag else (),
            )

        # Multi-token end tags with trailing whitespace (e.g. "</think>\n\n" ->
        # [128822, 271]): emit TokenFormat for the single-token close delimiter
        # plus a const_string suffix so XGrammar forces the exact end token
        # instead of matching BPE byte prefixes like "<" or "</".
        if len(resolved_ids) > 1 and normalized_end_tag:
            stripped_end_tag = normalized_end_tag.rstrip(" \t\r\n")
            trailing_suffix = normalized_end_tag[len(stripped_end_tag) :]
            if stripped_end_tag and trailing_suffix and tokenizer is not None:
                prefix_ids = _encode_think_tag(tokenizer, stripped_end_tag)
                if len(prefix_ids) == 1 and prefix_ids[0] == resolved_ids[0]:
                    return cls(
                        tag_begin="",
                        tag_end={"type": "token", "token": prefix_ids[0]},
                        suffix=trailing_suffix,
                        no_think_excludes=(normalized_end_tag, stripped_end_tag),
                    )

        return cls(tag_begin="", tag_end=normalized_end_tag)

    def prefix_format(self, max_thinking_tokens: int) -> Dict[str, Any]:
        # XGrammar's any_text only auto-excludes string end markers, not
        # TokenFormat end ids; any_tokens excludes detected end token ids so
        # natural early </think> immediately transitions to the final grammar.
        content_type = "any_tokens" if _is_token_format(self.tag_end) else "any_text"
        think_tag: Dict[str, Any] = {
            "type": "tag",
            "begin": "" if self.begin_token_ids else self.tag_begin,
            "content": {
                "type": content_type,
                "max_tokens": max_thinking_tokens,
            },
            "end": self.tag_end,
        }
        elements: List[Dict[str, Any]] = [
            {"type": "token", "token": int(tid)} for tid in self.begin_token_ids
        ]
        elements.append(think_tag)
        if self.suffix:
            elements.append({"type": "const_string", "value": self.suffix})
        if len(elements) == 1:
            return think_tag
        return {
            "type": "sequence",
            "elements": elements,
        }


@dataclass(frozen=True)
class ResponseFormatPlan:
    """Pure result of compiling the response format for one request."""

    final_constraint: Optional[GrammarConstraint]
    engine_constraint: Optional[GrammarConstraint]

    @classmethod
    def compile(
        cls,
        config: Any,
        reasoning_format: Optional[ReasoningFormat] = None,
    ) -> "ResponseFormatPlan":
        from rtp_llm.config.generate_config import ThinkingMode

        final_constraint = _resolve_final_constraint(config)
        thinking_mode = _resolved_thinking_mode(config)

        if thinking_mode in (ThinkingMode.ENABLED, ThinkingMode.ADAPTIVE):
            if config.has_num_beams() or config.num_return_sequences > 1:
                raise FtRuntimeException(
                    ExceptionType.ERROR_INPUT_FORMAT_ERROR,
                    "thinking mode does not support beam search or "
                    "num_return_sequences > 1 because it uses "
                    "grammar-constrained decoding",
                )
            if reasoning_format is None:
                raise FtRuntimeException(
                    ExceptionType.ERROR_INPUT_FORMAT_ERROR,
                    "reasoning_format is required for enabled or adaptive thinking",
                )
            final_format = (
                final_constraint.final_format_node()
                if final_constraint is not None
                else {"type": "any_text"}
            )
            if thinking_mode == ThinkingMode.ADAPTIVE:
                envelope = _adaptive_reasoning_envelope(
                    reasoning_format,
                    config.max_thinking_tokens,
                    final_format,
                )
            else:
                envelope = _reasoning_envelope(
                    reasoning_format,
                    config.max_thinking_tokens,
                    final_format,
                )
            engine_constraint = GrammarConstraint(
                "structural_tag",
                envelope,
            ).normalized()
        else:
            if final_constraint is not None and (
                config.has_num_beams() or config.num_return_sequences > 1
            ):
                raise FtRuntimeException(
                    ExceptionType.ERROR_INPUT_FORMAT_ERROR,
                    "grammar-constrained decoding does not support beam search or "
                    "num_return_sequences > 1",
                )
            engine_constraint = final_constraint

        return cls(final_constraint, engine_constraint)

    def apply_to_config(self, config: Any) -> None:
        config.response_format = None
        if self.engine_constraint is None:
            GrammarConstraint.clear_from_config(config)
        else:
            self.engine_constraint.apply_to_config(config)
        validate_engine_ready(config)


def _resolved_thinking_mode(config: Any) -> "ThinkingMode":
    """Resolve the legacy boolean without importing GenerateConfig at module load."""

    from rtp_llm.config.generate_config import ThinkingMode

    if config.thinking_mode == ThinkingMode.ADAPTIVE:
        return ThinkingMode.ADAPTIVE
    return ThinkingMode.ENABLED if config.in_think_mode else ThinkingMode.DISABLED


def _uses_reasoning_envelope(config: Any) -> bool:
    from rtp_llm.config.generate_config import ThinkingMode

    return _resolved_thinking_mode(config) in (
        ThinkingMode.ENABLED,
        ThinkingMode.ADAPTIVE,
    )


def _resolve_final_constraint(config: Any) -> Optional[GrammarConstraint]:
    response_format = config.response_format
    direct_constraints = GrammarConstraint.collect_from_config(config)

    if response_format is not None:
        if not isinstance(response_format, ResponseFormat):
            raise FtRuntimeException(
                ExceptionType.ERROR_INPUT_FORMAT_ERROR,
                "response_format must be a validated ResponseFormat object",
            )
        if direct_constraints:
            names = ", ".join(c.name for c in direct_constraints)
            raise FtRuntimeException(
                ExceptionType.ERROR_INPUT_FORMAT_ERROR,
                f"response_format conflicts with grammar field(s): {names}",
            )
        constraint = GrammarConstraint.from_response_format(response_format)
        return constraint.normalized() if constraint is not None else None

    for constraint in direct_constraints:
        constraint.validate_not_empty()
    if len(direct_constraints) > 1:
        names = " / ".join(GRAMMAR_FIELD_NAMES)
        raise FtRuntimeException(
            ExceptionType.UNSUPPORTED_OPERATION,
            f"only one grammar constraint ({names}) may be set per request",
        )
    if not direct_constraints:
        return None
    return direct_constraints[0].normalized()


def _reasoning_sequence(
    reasoning_format: ReasoningFormat,
    max_thinking_tokens: int,
    final_format: Dict[str, Any],
) -> Dict[str, Any]:
    reasoning_prefix = reasoning_format.prefix_format(max_thinking_tokens)
    if reasoning_prefix.get("type") == "sequence":
        elements = list(reasoning_prefix["elements"]) + [final_format]
    else:
        elements = [reasoning_prefix, final_format]
    return {"type": "sequence", "elements": elements}


def _reasoning_envelope(
    reasoning_format: ReasoningFormat,
    max_thinking_tokens: int,
    final_format: Dict[str, Any],
) -> Dict[str, Any]:
    return {
        "type": "structural_tag",
        "format": _reasoning_sequence(
            reasoning_format, max_thinking_tokens, final_format
        ),
    }


def _add_no_think_excludes(
    final_format: Dict[str, Any], reasoning_format: ReasoningFormat
) -> Dict[str, Any]:
    """Keep think boundary tags out of an unconstrained no-think branch."""

    result = copy.deepcopy(final_format)
    if result.get("type") not in ("any_text", "triggered_tags"):
        return result
    excludes = list(result.get("excludes") or [])
    boundaries = (
        reasoning_format.tag_begin,
        reasoning_format.tag_end,
        *reasoning_format.no_think_excludes,
    )
    for boundary in boundaries:
        if isinstance(boundary, str) and boundary and boundary not in excludes:
            excludes.append(boundary)
    if excludes:
        result["excludes"] = excludes
    return result


def _adaptive_reasoning_envelope(
    reasoning_format: ReasoningFormat,
    max_thinking_tokens: int,
    final_format: Dict[str, Any],
) -> Dict[str, Any]:
    if not reasoning_format.tag_begin:
        raise FtRuntimeException(
            ExceptionType.ERROR_INPUT_FORMAT_ERROR,
            "adaptive thinking requires a non-empty think start tag",
        )
    return {
        "type": "structural_tag",
        "format": {
            "type": "or",
            "elements": [
                _reasoning_sequence(
                    reasoning_format, max_thinking_tokens, final_format
                ),
                _add_no_think_excludes(final_format, reasoning_format),
            ],
        },
    }


def prepare_response_format(
    config: Any,
    reasoning_format: Optional[ReasoningFormat] = None,
) -> Optional[GrammarConstraint]:
    """Compile and install the engine constraint at request entry."""

    if config._reasoning_envelope_applied:
        final_constraint = config._reasoning_final_constraint
        if _uses_reasoning_envelope(config):
            validate_engine_ready(config)
            return final_constraint
        restore_final_constraint(config, final_constraint)
        return final_constraint

    plan = ResponseFormatPlan.compile(config, reasoning_format=reasoning_format)
    plan.apply_to_config(config)
    if _uses_reasoning_envelope(config):
        config._reasoning_envelope_applied = True
        config._reasoning_final_constraint = plan.final_constraint
    return plan.final_constraint


def validate_engine_ready(config: Any) -> None:
    """Read-only grammar assertion used at the RPC boundary."""

    if config.response_format is not None:
        raise FtRuntimeException(
            ExceptionType.ERROR_INPUT_FORMAT_ERROR,
            "response_format must be prepared before engine serialization",
        )

    constraint = GrammarConstraint.resolve_from_config(config)
    if constraint is not None and constraint.normalized() != constraint:
        raise FtRuntimeException(
            ExceptionType.ERROR_INPUT_FORMAT_ERROR,
            f"{constraint.name} must be normalized before engine serialization",
        )


def restore_final_constraint(
    config: Any,
    constraint: Optional[GrammarConstraint],
) -> None:
    """Install the saved post-reasoning constraint for Dash SC phase 2."""

    config.response_format = None
    config._reasoning_envelope_applied = False
    config._reasoning_final_constraint = None
    if constraint is None:
        GrammarConstraint.clear_from_config(config)
    else:
        constraint.apply_to_config(config)
    validate_engine_ready(config)
