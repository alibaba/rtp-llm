import copy
import hashlib
import logging
import time
from collections.abc import Mapping
from enum import IntEnum
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Union

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    PrivateAttr,
    TypeAdapter,
    ValidationError,
    field_serializer,
    field_validator,
    model_validator,
)

from rtp_llm.config.exceptions import ExceptionType, FtRuntimeException
from rtp_llm.config.generate_config_normalizer import GenerateConfigNormalizer
from rtp_llm.config.grammar_constraint import parse_json_grammar_value
from rtp_llm.config.response_format import (
    ResponseFormat,
    normalize_think_tag,
    parse_response_format,
)
from rtp_llm.config.thinking_mode import (
    INT32_MAX,
    THINK_MODE_ADAPTIVE,
    THINK_MODE_DISABLED,
    THINK_MODE_ENABLED,
    normalize_think_mode,
)
from rtp_llm.ops import RoleType
from rtp_llm.utils.check_util import *
from rtp_llm.utils.util import check_with_info

if TYPE_CHECKING:
    from rtp_llm.config.grammar_constraint import GrammarConstraint
    from rtp_llm.config.response_format_compiler import ReasoningFormat


class RequestFormat:
    RAW = "raw"
    CHAT_API = "chatapi"


class ReturnAllProbsMode:
    NONE = 0
    DEFAULT = 1
    ORIGINAL = 2


class ThinkingMode(IntEnum):
    UNSPECIFIED = 0
    DISABLED = 1
    ADAPTIVE = 2
    ENABLED = 3


def thinking_mode_from_value(value: Any) -> ThinkingMode:
    normalized = normalize_think_mode(value)
    return {
        THINK_MODE_DISABLED: ThinkingMode.DISABLED,
        THINK_MODE_ADAPTIVE: ThinkingMode.ADAPTIVE,
        THINK_MODE_ENABLED: ThinkingMode.ENABLED,
    }[normalized]


class RoleAddr(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    role: RoleType
    ip: str
    http_port: int
    grpc_port: int

    @field_validator("role", mode="before")
    @classmethod
    def validate_role(cls, v):
        """Convert proto enum (int) to RoleType enum for deserialization."""
        if isinstance(v, int):
            return RoleType(v)
        elif isinstance(v, RoleType):
            return v
        elif isinstance(v, str):
            return getattr(RoleType, v.upper())
        else:
            raise ValueError(
                f"RoleType must be an int, str, or RoleType enum, got {type(v)}"
            )

    @field_serializer("role")
    def serialize_role(self, role: RoleType, _info) -> str:
        """Serialize RoleType enum to its name string for JSON serialization."""
        return role.name


# === 跨序列去重共享常量（SYNC: 必须与 RecommendationLogitsProcessor.cc 保持一致） ===
# 对应 C++ kDivergeStartComboWarnThreshold，更改时两侧同步 + test_generate_config_validators.py 会断言一致。
_DIVERGE_START_COMBO_WARN_THRESHOLD = 100
# 对应 C++ kMaxDivergeDepth，超过此值的 num_return_sequences 可能导致采样质量退化。
_MAX_DIVERGE_DEPTH = 8
# 警告限流状态：与 C++ INTERVAL_LOG(300) 对齐，每 300 秒最多输出一次。
# NOTE: 模块级全局无锁读改写，多线程下可能偶发多输出/少输出一次告警，
# 仅影响告警频率不影响正确性，可接受。
_SANITIZE_WARN_INTERVAL = 300  # seconds
_last_sanitize_warn_time: float = 0.0
_last_downgrade_warn_time: float = 0.0

# Fields owned by trusted renderer/RPC code. Request parsing must consume and
# ignore client values for these names; internal model_copy(update=...) calls
# deliberately bypass validation when enabling the side channel.
INTERNAL_GENERATE_CONFIG_FIELDS = frozenset({"frontend_metric_streaming"})


def _reset_sanitize_warn_state():
    """Reset rate-limiting state for testing. NOT for production use."""
    global _last_sanitize_warn_time, _last_downgrade_warn_time
    _last_sanitize_warn_time = 0.0
    _last_downgrade_warn_time = 0.0


class GenerateConfig(BaseModel):
    # --- private attrs（不参与序列化/schema，生命周期与实例绑定） ---
    _diverge_depth_warned: bool = PrivateAttr(default=False)
    _ban_auto_downgraded: bool = PrivateAttr(default=False)
    _reasoning_envelope_applied: bool = PrivateAttr(default=False)
    _reasoning_final_constraint: Any = PrivateAttr(default=None)

    max_new_tokens: int = 32000
    # only for qwen agent fncall check max input tokens
    max_input_tokens: int = 32000
    max_thinking_tokens: int = 32000
    in_think_mode: bool = (
        False  # same as `enable_thinking` in chat_template_kwargs, discard one in the future
    )
    thinking_mode: ThinkingMode = ThinkingMode.UNSPECIFIED
    chat_template_kwargs: Optional[Dict[str, Any]] = None
    begin_think_token_ids: List[int] = []
    end_think_token_ids: List[int] = []
    num_beams: int = 1
    variable_num_beams: List[int] = []
    do_sample: bool = True
    # 0 mean not use num_return_sequences,
    # whether to enable num_return_sequences, the output format of the results is inconsistent.
    num_return_sequences: int = 0
    top_k: Union[List[int], int] = 0
    top_p: Union[List[float], float] = 1.0
    temperature: Union[List[float], float] = 1.0
    repetition_penalty: Union[List[float], float] = 1.0
    presence_penalty: Union[List[float], float] = 0.0
    frequency_penalty: Union[List[float], float] = 0.0
    min_new_tokens: int = 0
    no_repeat_ngram_size: Optional[Union[List[int], int]] = None
    # 生成式推荐：组合 token 粒度去重与曝光过滤。
    # combo_token_size 表示一个商品由多少个连续 token 组成（例如三层语义 ID = 3），0 表示关闭该功能。
    # banned_combo_token_ids 是禁止生成的商品 token 组合列表，每项长度必须等于 combo_token_size。
    # auto_parse_banned_combo 为 True 时，frontend 会自动从 prompt 中解析「已推荐曝光的商品序列」并
    # 填充到 banned_combo_token_ids；默认关闭，避免影响非推荐场景。
    combo_token_size: int = 0
    banned_combo_token_ids: List[List[int]] = []
    auto_parse_banned_combo: bool = False
    # 跨序列 combo 去重：当 num_return_sequences > 1 时，任一序列生成完整 combo 后自动广播到
    # 其他序列的 banned_combos，确保多条序列输出互不重复。默认关闭。
    # 跨序列去重开关（primary-protected 非对称模式）：开启后，主序列（序列 0）仅保留自身 ban、
    # 不受其他序列影响；补充序列接收所有序列 banned_combos 并集，保证彼此不重复。
    # 注意：enable_cross_sequence_ban 必须与 num_return_sequences(>1)、combo_token_size(>=2)
    # 在同一次 GenerateConfig 构造中给出。若条件不满足会被自动降级；
    # 后续 update()/update_and_pop() 补齐条件后会自动重新启用（仅限曾被自动降级的情况）。
    enable_cross_sequence_ban: bool = False
    # 跨序列分叉起始商品位置：前 N 个商品所有序列保持 greedy 一致，
    # 从第 N+1 个商品开始对非主序列施加 top-K 遮蔽制造分叉。默认 0（立即分叉）。
    cross_seq_diverge_start_combo: int = 0

    random_seed: Optional[Union[List[int], int]] = None
    top_p_decay: Optional[Union[List[float], float]] = None
    top_p_min: Optional[Union[List[float], float]] = None
    top_p_reset_ids: Optional[Union[List[int], int]] = None
    stop_words_str: List[str] = []
    stop_words_list: List[List[int]] = []
    bad_words_list: Optional[Union[List[List[List[int]]], List[List[int]]]] = None
    eos_token_id: Optional[Union[List[int], int]] = None
    pad_token_id: Optional[Union[List[int], int]] = None
    bos_token_id: Optional[Union[List[int], int]] = None
    using_hf_sampling: bool = False
    print_stop_words: bool = False
    timeout_ms: Optional[int] = -1
    ttft_timeout_ms: Optional[int] = -1
    traffic_reject_priority: Optional[int] = 100
    # Auto-TPm QoS priority (30/40/50/60/70). Set from the
    # x-dashscope-inner-qos-level HTTP header at the endpoint layer so
    # it survives IPC to the dash_sc enqueue loop, where GenerateInput
    # .headers may be absent.
    qos_priority: Optional[int] = None
    chat_id: Optional[str] = None
    task_id: Optional[Union[str, int]] = None
    request_format: str = RequestFormat.RAW
    # Deprecated request-only compatibility alias. It is normalized to
    # response_format immediately and never serialized to the engine.
    json_format: bool = Field(default=False, exclude=True, repr=False)
    response_format: Optional[ResponseFormat] = None
    # Keep JSON-valued grammar fields structured internally. The model RPC
    # boundary serializes them to the strings expected by the C++ engine.
    json_schema: Optional[Union[Dict[str, Any], bool]] = None
    regex: Optional[str] = None
    ebnf: Optional[str] = None
    structural_tag: Optional[Dict[str, Any]] = None
    # calculate_loss style: 0 for not calculate; 1 for sum; 2 for each token
    calculate_loss: int = 0
    return_logits: bool = False
    logits_index: Optional[int] = None
    # prompt scoring: return logits for all positions in the input sequence
    return_prompt_logits: bool = False
    prompt_logits_top_k: int = 64
    prompt_logits_start: int = -1
    prompt_logits_end: int = -1
    return_target_logprob: bool = True
    return_incremental: bool = False
    return_hidden_states: bool = False
    return_all_hidden_states: bool = False
    # Capture requires reuse_cache=False. Effective max_new_tokens == 0 plus
    # capture=True requires admission and this forward's synchronous capture success;
    # transient admission rejection precedes any reservation/publication.
    # Success does not guarantee publication completion; consumers must confirm ready.
    # Bare zero-token prefill and positive-token capture remain best-effort (fail-open).
    capture_hidden_states: bool = False
    hidden_states_cut_dim: int = 0
    normalized_hidden_states: bool = False
    select_tokens_str: List[str] = []
    select_tokens_id: List[int] = []
    return_input_ids: bool = False
    return_output_ids: bool = False
    md5_value: str = ""
    custom_prop: str = "{}"
    sp_advice_prompt: str = ""
    sp_advice_prompt_token_ids: List[int] = []
    sp_edit: bool = False
    force_disable_sp_run: bool = False
    force_sp_accept: bool = False
    return_cum_log_probs: bool = False
    return_all_probs: int = ReturnAllProbsMode.NONE
    return_logprobs: bool = False
    top_logprobs: int = Field(default=0, strict=True)
    return_softmax_probs: bool = False
    aux_info: bool = True
    can_use_pd_separation: bool = True
    gen_timeline: bool = False
    profile_light: bool = False
    profile_step: int = 3
    profile_trace_name: str = ""
    out_prefix: str = ""
    # for load balance
    role_addrs: List[RoleAddr] = []
    trace_id: str = ""

    ignore_eos: bool = False
    skip_special_tokens: bool = False
    # lora
    adapter_name: Optional[Union[str, List[str]]] = None
    is_streaming: bool = False
    # Internal backend side-channel: emit private counter progress frames for
    # frontend TPS accounting without changing public streaming semantics.
    frontend_metric_streaming: bool = Field(default=False, exclude=True)

    # multimodal preprocess
    resized_shape: Optional[List[int]] = None
    max_pixels: Optional[int] = None
    max_long_side_pixel: int = -1
    min_pixels: Optional[int] = None
    fps: Optional[int] = None
    min_frames: Optional[int] = None
    max_frames: Optional[int] = None
    crop_positions: Optional[List[float]] = None
    mm_timeout_ms: Optional[int] = None

    # whether add vision id in chat template; only use in frontend
    add_vision_id: bool = True

    # 是否允许tool_call专用的标签如<tool_call>作为content传出, 优化tool_call失败时的用户体验
    tool_call_message_extract_strategy: str = "default"  # default/skip_on_failure

    global_request_id: int = -1

    # 只有开启环境变量 REUSE_CACHE 时才生效
    reuse_cache: bool = True

    enable_device_cache: bool = True

    enable_memory_cache: bool = True

    enable_disk_cache: bool = True

    # Protocol compatibility: BlockTreeCache DEVICE uploads follow deployment backend configuration.
    enable_remote_cache: bool = True
    # Optional per-request opt-out. Missing preserves the service-level behavior.
    enable_p2p_writeback: Optional[bool] = None

    group_timeout: Optional[int] = None  # ms

    unique_key: str = ""

    # --- validators（统一放在所有 field 声明之后） ---

    @model_validator(mode="before")
    @classmethod
    def _ignore_external_internal_fields(cls, values: Any) -> Any:
        mapping = cls._reject_export_hidden_states(values)
        if mapping is None or not INTERNAL_GENERATE_CONFIG_FIELDS.intersection(mapping):
            return values
        sanitized = dict(mapping)
        for key in INTERNAL_GENERATE_CONFIG_FIELDS:
            sanitized.pop(key, None)
        return sanitized

    @staticmethod
    def _reject_export_hidden_states(values: Any) -> Optional[Mapping]:
        match values:
            case Mapping():
                if "export_hidden_states" in values:
                    raise ValueError(
                        "export_hidden_states is not supported; use capture_hidden_states"
                    )
                return values
        return None

    @staticmethod
    def _sanitize_diverge_start_combo(v: "int | str | None") -> int:
        """将 cross_seq_diverge_start_combo 规范化为非负 int32 范围内的整数。

        供 field_validator（构造路径）和 update()/update_and_pop()（请求路径）共同复用，
        确保任何入口的值都经过相同的 clamp/类型兜底。

        上下界钳制：
          - 下界：负值 clamp 到 0
          - 上界：超过 INT32_MAX 的值 clamp 到 INT32_MAX，避免 trans_input protobuf 序列化时
            触发 ValueError（C++ 侧 int32_t 对应）。超大值的实际语义等价于“永不分叉”。

        NOTE on rate-limiting: 与 C++ INTERVAL_LOG(300) 对齐，非法值告警每 300 秒最多输出一次，
        避免畸形客户端高 QPS 下无界日志刷屏。
        """
        global _last_sanitize_warn_time
        if v is None:
            return 0
        try:
            val = int(v)
        except (TypeError, ValueError) as e:
            now = time.monotonic()
            if now - _last_sanitize_warn_time >= _SANITIZE_WARN_INTERVAL:
                logging.getLogger(__name__).warning(
                    "cross_seq_diverge_start_combo received non-integer value %r, defaulting to 0: %s",
                    v,
                    e,
                )
                _last_sanitize_warn_time = now
            return 0
        if val < 0:
            now = time.monotonic()
            if now - _last_sanitize_warn_time >= _SANITIZE_WARN_INTERVAL:
                logging.getLogger(__name__).warning(
                    "cross_seq_diverge_start_combo is negative (%d), clamped to 0", val
                )
                _last_sanitize_warn_time = now
            return 0
        if val > INT32_MAX:
            now = time.monotonic()
            if now - _last_sanitize_warn_time >= _SANITIZE_WARN_INTERVAL:
                logging.getLogger(__name__).warning(
                    "cross_seq_diverge_start_combo exceeds int32 max (%d), clamped to %d",
                    val,
                    INT32_MAX,
                )
                _last_sanitize_warn_time = now
            return INT32_MAX
        # "过大" 告警已移至 _check_cross_seq_ban_compatibility，仅在特性启用时触发，
        # 与 C++ 侧 (enable_cross_seq_ban && diverge_start_combo > threshold) 行为一致。
        return val

    @field_validator("cross_seq_diverge_start_combo", mode="before")
    @classmethod
    def _clamp_diverge_start_combo(cls, v):
        """构造路径入口：委托给 _sanitize_diverge_start_combo。"""
        return cls._sanitize_diverge_start_combo(v)

    @field_validator("max_new_tokens")
    @classmethod
    def _validate_max_new_tokens(cls, value: int) -> int:
        if value < 0:
            raise ValueError(
                f"max_new_tokens must be greater than or equal to 0, got {value}"
            )
        return value

    @model_validator(mode="after")
    def _check_cross_seq_ban_compatibility(self):
        """cross_sequence_ban 与多项配置不兼容时直接禁用，一次性报告所有不兼容原因。

        NOTE on rate-limiting:
          - 不兼容降级 WARNING：每次调用无条件触发（保证即时性）。
          - 采样质量软告警（超 depth）：通过 _diverge_depth_warned (PrivateAttr) 标志去重，
            同一 GenerateConfig 实例生命周期内最多输出一次。若 update() 修改了
            num_return_sequences 使其重新超 depth，标志会被重置以允许再次告警。
          - C++ 侧使用 INTERVAL_LOG(300) 是因为 fromGenerateInput 在高 QPS 下可能
            对同一配置反复调用，属不同场景。
        """
        if not self.enable_cross_sequence_ban:
            # “先建后补”场景补救：若特性曾被自动降级且当前条件已全部满足，重新启用并继续校验。
            # 解决 request_extractor 两次 update_and_pop 分步合并导致的误降级问题。
            if (
                self._ban_auto_downgraded
                and not self.has_num_beams()
                and self.combo_token_size >= 2
                and self.num_return_sequences > 1
            ):
                self.enable_cross_sequence_ban = True
                self._ban_auto_downgraded = False
                logging.getLogger(__name__).info(
                    "enable_cross_sequence_ban re-enabled: conditions now satisfied after incremental update"
                )
                # 不 return，继续执行下方 depth/过大 告警校验
            else:
                return self
        # SYNC: 以下判定条件必须与 C++ RecommendationLogitsProcessor.cc::fromGenerateInput
        # 中 enable_cross_seq_ban 的计算逻辑保持一致（取反关系）。
        # 同步保障机制：
        #   - 常量：static_assert 钉住 kMaxDivergeDepth / kDivergeStartComboWarnThreshold
        #   - 启用条件逻辑：人工维护双份真值表测试，无运行期交叉校验
        #   - 生产映射：C++ 测试中断言 batchSize(0)==max(num,1) 等价性
        # ━━ 新增/修改启用条件时的 CHECKLIST ━━
        #   1. 同步修改另一侧的判定逻辑
        #   2. 更新双侧真值表测试：
        #      Python: TestCrossLanguageConstantSync::test_enable_conditions_sync
        #      C++:    RecommendationLogitsProcessorTest::testEnableConditionsTruthTable
        #   3. 确认新条件在双侧真值表中均有覆盖（正反例）
        #   未来演进：若条件进一步增多，应将真值表落为共享 JSON 数据文件（单一真源）。
        reasons: list = []
        if self.has_num_beams():
            reasons.append(
                f"incompatible with beam search (max_num_beams={self.max_num_beams()})"
            )
        if self.combo_token_size < 2:
            reasons.append(f"combo_token_size must be >=2, got {self.combo_token_size}")
        if self.num_return_sequences <= 1:
            reasons.append(
                f"num_return_sequences must be >1, got {self.num_return_sequences}"
            )
        if reasons:
            global _last_downgrade_warn_time
            now = time.monotonic()
            if now - _last_downgrade_warn_time >= _SANITIZE_WARN_INTERVAL:
                logging.getLogger(__name__).warning(
                    "enable_cross_sequence_ban disabled: %s", "; ".join(reasons)
                )
                _last_downgrade_warn_time = now
            self.enable_cross_sequence_ban = False
            self._ban_auto_downgraded = True
        elif self.num_return_sequences - 1 > _MAX_DIVERGE_DEPTH:
            # 软告警去重：同一实例生命周期内最多输出一次，避免 update() 多次调用时形成日志噪声。
            if not self._diverge_depth_warned:
                logging.getLogger(__name__).warning(
                    "num_return_sequences=%d exceeds recommended max diverge depth %d, "
                    "sampling quality may degrade for higher-indexed sequences",
                    self.num_return_sequences,
                    _MAX_DIVERGE_DEPTH,
                )
                self._diverge_depth_warned = True
        # 「过大」告警：仅在特性最终仍然启用时触发（reasons 为空），与 C++ 侧行为一致
        # （SYNC: C++ else if (enable_cross_seq_ban && diverge_start_combo > kDivergeStartComboWarnThreshold)）
        if (
            not reasons
            and self.cross_seq_diverge_start_combo > _DIVERGE_START_COMBO_WARN_THRESHOLD
        ):
            logging.getLogger(__name__).warning(
                "cross_seq_diverge_start_combo=%d is very large, top-K diverge masking may never activate",
                self.cross_seq_diverge_start_combo,
            )
        return self

    @field_validator("return_all_probs", mode="before")
    @classmethod
    def _coerce_return_all_probs(cls, v):
        """Legacy bool → ReturnAllProbsMode int. True → DEFAULT, False → NONE.

        return_all_probs was a `bool` field before the ORIGINAL/DEFAULT/NONE three-state
        refactor. Old callers may still pass `True/False`; pydantic strict mode would
        otherwise reject the bool→int implicit conversion.
        """
        if isinstance(v, bool):
            return ReturnAllProbsMode.DEFAULT if v else ReturnAllProbsMode.NONE
        return v

    @field_validator("response_format", mode="before")
    @classmethod
    def _parse_response_format(cls, value):
        return parse_response_format(value)

    @field_validator("json_schema", mode="before")
    @classmethod
    def _parse_json_schema(cls, value):
        return parse_json_grammar_value("json_schema", value)

    @field_validator("structural_tag", mode="before")
    @classmethod
    def _parse_structural_tag(cls, value):
        return parse_json_grammar_value("structural_tag", value)

    def _consume_legacy_json_format(self) -> None:
        if not self.json_format:
            return
        if (
            self.response_format is None
            and self.json_schema is None
            and self.regex is None
            and self.ebnf is None
            and self.structural_tag is None
        ):
            self.response_format = ResponseFormat(type="json_object")
        self.json_format = False

    def _validate_prefill_only(self) -> None:
        # Match C++ validatePrefillOnly(): reject negative limits before prompt
        # scoring can normalize them, even outside prefill-only mode.
        self._validate_max_new_tokens(self.max_new_tokens)
        if self.return_prompt_logits:
            self.enforce_prompt_scoring_constraints()
        if not self.is_prefill_only():
            return
        unsupported = {
            "min_new_tokens": self.min_new_tokens > 0,
            "num_beams": self.num_beams > 1,
            "variable_num_beams": bool(self.variable_num_beams),
            "num_return_sequences": self.num_return_sequences > 1,
            "return_logits": self.return_logits,
            "return_logprobs": self.return_logprobs,
            "calculate_loss": self.calculate_loss != 0,
            "return_softmax_probs": self.return_softmax_probs,
            "return_all_probs": self.return_all_probs != ReturnAllProbsMode.NONE,
            "return_logprobs": self.return_logprobs,
            "return_cum_log_probs": self.return_cum_log_probs,
            "return_hidden_states": self.return_hidden_states,
            "return_all_hidden_states": self.return_all_hidden_states,
        }
        for field, enabled in unsupported.items():
            if enabled:
                raise ValueError(f"max_new_tokens == 0 does not support {field}")

    @model_validator(mode="after")
    def _normalize_legacy_json_format(self):
        self._consume_legacy_json_format()
        return self

    @model_validator(mode="after")
    def _validate_prefill_only_config(self):
        self._validate_prefill_only()
        return self

    def gen_hash_value(self):
        cp = copy.copy(self)
        cp.max_new_tokens = 0
        cp.chat_id = None
        cp.random_seed = None
        cp.md5_value = ""
        cp.timeout_ms = -1
        self.md5_value = hashlib.md5(cp.__str__().encode()).hexdigest()

    def max_num_beams(self):
        return (
            self.num_beams
            if len(self.variable_num_beams) == 0
            else max(self.variable_num_beams)
        )

    def is_prefill_only(self) -> bool:
        return self.max_new_tokens == 0

    def has_num_beams(self):
        return self.max_num_beams() > 1

    def is_same(self, config: "GenerateConfig") -> bool:
        return self.md5_value == config.md5_value

    @staticmethod
    def _parse_update_value(key: str, value: Any) -> Any:
        """Normalize fields whose Pydantic validators assignment bypasses."""
        if key in ("json_schema", "structural_tag"):
            return parse_json_grammar_value(key, value)
        if key == "response_format":
            try:
                return parse_response_format(value)
            except (TypeError, ValueError) as e:
                raise FtRuntimeException(
                    ExceptionType.ERROR_INPUT_FORMAT_ERROR,
                    f"response_format must be valid: {str(e)}",
                ) from e
        return value

    def _apply_update(self, new: Dict[str, Any]) -> set[str]:
        updated_fields: set[str] = set()
        model_fields = type(self).model_fields
        for key, value in new.items():
            if key in INTERNAL_GENERATE_CONFIG_FIELDS:
                updated_fields.add(key)
                continue
            if key not in model_fields:
                continue
            parsed_value = self._parse_update_value(key, value)
            if key == "cross_seq_diverge_start_combo":
                parsed_value = self._sanitize_diverge_start_combo(parsed_value)
            elif key == "return_all_probs":
                parsed_value = self._coerce_return_all_probs(parsed_value)
            try:
                validated_value = TypeAdapter(
                    model_fields[key].annotation
                ).validate_python(parsed_value)
            except ValidationError as e:
                raise FtRuntimeException(
                    ExceptionType.ERROR_INPUT_FORMAT_ERROR,
                    f"{key}: {str(e)}",
                ) from e
            if key == "max_new_tokens":
                try:
                    validated_value = self._validate_max_new_tokens(validated_value)
                except ValueError as e:
                    raise FtRuntimeException(
                        ExceptionType.ERROR_INPUT_FORMAT_ERROR, str(e)
                    ) from e
            setattr(self, key, validated_value)
            updated_fields.add(key)
        # setattr 不会触发 field_validator / model_validator，手动补偿：
        # 1) 若 num_return_sequences 变化，重置深度告警标志以允许重新检测
        if "num_return_sequences" in new:
            self._diverge_depth_warned = False
        # 2) 用户显式传入 enable_cross_sequence_ban 时，视为重新表态，清除自动降级标志
        if "enable_cross_sequence_ban" in new:
            self._ban_auto_downgraded = False
        # 3) 兼容 structured-output 旧入口
        self._consume_legacy_json_format()
        # 4) prefill-only 仅支持基础 target prefill/capture，并且必须执行完整 prompt
        try:
            self._validate_prefill_only()
        except ValueError as e:
            raise FtRuntimeException(
                ExceptionType.ERROR_INPUT_FORMAT_ERROR, str(e)
            ) from e
        # 5) 跨序列去重兼容性
        self._check_cross_seq_ban_compatibility()
        # Do not run full validate() here: update() also loads checkpoint
        # generation_config.json, whose unrelated startup semantics are unchanged.
        return updated_fields

    def _validated_update(
        self, new: Dict[str, Any]
    ) -> tuple["GenerateConfig", set[str]]:
        try:
            self._reject_export_hidden_states(new)
        except ValueError as e:
            raise FtRuntimeException(
                ExceptionType.ERROR_INPUT_FORMAT_ERROR, str(e)
            ) from e
        candidate = self.model_copy(deep=True)
        updated_fields = candidate._apply_update(new)
        return candidate, updated_fields

    def _commit_update(self, candidate: "GenerateConfig") -> None:
        # Keep the instance identity while replacing the validated state. Updating
        # the mappings avoids depending on Pydantic's private attribute layout and
        # preserves PrivateAttr state as part of the atomic commit.
        self.__dict__.clear()
        self.__dict__.update(candidate.__dict__)
        self.__pydantic_extra__ = (
            None
            if candidate.__pydantic_extra__ is None
            else candidate.__pydantic_extra__.copy()
        )
        self.__pydantic_fields_set__ = candidate.__pydantic_fields_set__.copy()
        self.__pydantic_private__ = (
            None
            if candidate.__pydantic_private__ is None
            else candidate.__pydantic_private__.copy()
        )

    def update(self, new: Dict[str, Any]):
        """Normalize and validate a batch update atomically before applying it.

        Declared fields are updated on a deep-copied candidate. Field-specific
        normalization, annotation coercion, prefill-only validation, and existing
        cross-sequence compatibility checks run before commit. This intentionally
        does not run full ``validate()``, so unrelated checkpoint
        ``generation_config.json`` startup semantics remain unchanged. Pydantic
        type failures are exposed as ``FtRuntimeException`` and leave this config
        unchanged.

        降级/重启用语义：
          - 当条件不满足时，enable_cross_sequence_ban 会被自动降级为 False。
          - 若后续 update 补齐了条件，且开关是因自动降级而关闭的（而非用户从未开启），
            则会自动重新启用。这确保 request_extractor 两阶段合并不会导致误降级。
          - 若用户在同一次 update 中显式传入 enable_cross_sequence_ban，视为用户重新表态，
            自动重启用启发式不会覆盖其显式意图。
        """
        candidate, _ = self._validated_update(new)
        self._commit_update(candidate)

    def update_and_pop(self, new: Dict[str, Any]):
        """Validate atomically and return keys not consumed by the update."""
        candidate, updated_fields = self._validated_update(new)
        self._commit_update(candidate)
        return {k: v for k, v in new.items() if k not in updated_fields}

    @staticmethod
    def create_generate_config(
        generate_config: Dict[str, Any], **kwargs: Any
    ) -> "GenerateConfig":
        generate_config.update(kwargs)
        try:
            config = GenerateConfig(**generate_config)
        except Exception as e:
            raise FtRuntimeException(
                ExceptionType.ERROR_GENERATE_CONFIG_FORMAT,
                f"generate_config validate failed: {str(e)}",
            )
        config.validate()
        return config

    def convert_select_tokens(self, vocab_size, tokenizer):
        for token_str in self.select_tokens_str:
            self.select_tokens_id += tokenizer.encode(token_str)
        if not all(
            token_id < vocab_size and token_id >= 0
            for token_id in self.select_tokens_id
        ):
            raise FtRuntimeException(
                ExceptionType.ERROR_INPUT_FORMAT_ERROR,
                f"token_id in select_tokens_id {self.select_tokens_id} should be less than vocab_size {vocab_size}, and shoud not be negative",
            )

    def add_special_tokens(self, special_tokens: Any):
        # 这里假设外部传进来的stop_word_list和stop_word_str都不包含batch维度
        self.stop_words_list += special_tokens.stop_words_id_list
        self.stop_words_str += special_tokens.stop_words_str_list

    def finalize_response_format(
        self,
        reasoning_format: Optional["ReasoningFormat"] = None,
    ) -> Optional["GrammarConstraint"]:
        """Validate and install the one grammar constraint used by the engine.

        Repeated finalization reuses an installed reasoning envelope. RPC
        serialization only verifies the result without mutating the config.
        """

        from rtp_llm.config.response_format_compiler import prepare_response_format

        self.validate()
        return prepare_response_format(self, reasoning_format=reasoning_format)

    def add_thinking_params(
        self,
        tokenizer,
        generate_env_config,
        enable_thinking: Optional[bool] = None,
        reasoning_format: Optional["ReasoningFormat"] = None,
    ) -> Optional["GrammarConstraint"]:
        """Apply thinking fields and finalize structured-output grammar.

        This is the common grammar boundary for raw, OpenAI, and DashSC
        requests. Grammar-related fields must be complete before this call;
        later request enrichment may only update grammar-independent fields.
        """

        env_budget = getattr(generate_env_config, "max_thinking_tokens", None)
        if (
            env_budget is not None
            and "max_thinking_tokens" not in self.model_fields_set
        ):
            self.max_thinking_tokens = (
                GenerateConfigNormalizer.normalize_thinking_budget(int(env_budget))
            )
        requested_mode = self.thinking_mode
        if requested_mode == ThinkingMode.UNSPECIFIED and enable_thinking is None:
            requested_mode = thinking_mode_from_value(generate_env_config.think_mode)

        if requested_mode == ThinkingMode.ADAPTIVE:
            self.thinking_mode = ThinkingMode.ADAPTIVE
            self.in_think_mode = False
            if tokenizer and not self.begin_think_token_ids:
                think_start_tag = normalize_think_tag(
                    generate_env_config.think_start_tag
                )
                self.begin_think_token_ids = tokenizer.encode(
                    think_start_tag, add_special_tokens=False
                )

            if not self.end_think_token_ids:
                end_think_token_id = generate_env_config.think_end_token_id
                if end_think_token_id != -1:
                    self.end_think_token_ids = [end_think_token_id]
                elif tokenizer:
                    think_end_tag = normalize_think_tag(
                        generate_env_config.think_end_tag
                    )
                    self.end_think_token_ids = tokenizer.encode(
                        think_end_tag, add_special_tokens=False
                    )

            from rtp_llm.config.response_format_compiler import ReasoningFormat

            if reasoning_format is None:
                base_format = ReasoningFormat.from_generate_env_config(
                    generate_env_config,
                    end_think_token_ids=self.end_think_token_ids or None,
                    tokenizer=tokenizer,
                )
                reasoning_format = ReasoningFormat(
                    tag_begin=normalize_think_tag(generate_env_config.think_start_tag),
                    tag_end=base_format.tag_end,
                    suffix=base_format.suffix,
                    no_think_excludes=base_format.no_think_excludes,
                )
            return self.finalize_response_format(reasoning_format=reasoning_format)

        if enable_thinking is None:
            if requested_mode == ThinkingMode.ENABLED:
                enable_thinking = True
            elif requested_mode == ThinkingMode.DISABLED:
                enable_thinking = False
            else:
                enable_thinking = (
                    thinking_mode_from_value(generate_env_config.think_mode)
                    == ThinkingMode.ENABLED
                )

        # Preserve the pre-adaptive fixed-mode behavior. In particular, fixed
        # ENABLED does not require the model to emit a begin tag.
        end_think_token_id = generate_env_config.think_end_token_id
        self.end_think_token_ids = (
            [end_think_token_id] if end_think_token_id != -1 else []
        )
        if enable_thinking and tokenizer is not None and end_think_token_id == -1:
            think_end_tag = normalize_think_tag(generate_env_config.think_end_tag)
            self.end_think_token_ids = tokenizer.encode(
                think_end_tag, add_special_tokens=False
            )
        self.in_think_mode = bool(enable_thinking)
        self.thinking_mode = (
            ThinkingMode.ENABLED if self.in_think_mode else ThinkingMode.DISABLED
        )

        from rtp_llm.config.response_format_compiler import ReasoningFormat

        if self.in_think_mode and reasoning_format is None:
            reasoning_format = ReasoningFormat.from_generate_env_config(
                generate_env_config,
                end_think_token_ids=self.end_think_token_ids or None,
                tokenizer=tokenizer,
            )
        return self.finalize_response_format(
            reasoning_format=reasoning_format if self.in_think_mode else None
        )

    def add_stop_ids_from_str(self, tokenizer):
        ids_list = []
        for word in self.stop_words_str:
            if tokenizer is None:
                return
            else:
                token_id = tokenizer.convert_tokens_to_ids(word)
                if isinstance(token_id, int):
                    ids_list.append([token_id])
                elif isinstance(token_id, list):
                    ids_list.append(token_id)
                else:
                    ids_list.append(tokenizer.encode(word, add_special_tokens=True))

        # remove duplicate element
        for item in ids_list:
            if item not in self.stop_words_list:
                self.stop_words_list.append(item)

    def validate_pd_separation(self) -> None:
        if self.num_beams > 1 or self.variable_num_beams:
            raise FtRuntimeException(
                ExceptionType.INVALID_PARAMS,
                "PD separation does not support beam search or variable_num_beams",
            )
        if self.num_return_sequences > 1:
            raise FtRuntimeException(
                ExceptionType.INVALID_PARAMS,
                "PD separation does not support num_return_sequences > 1",
            )
        if self.return_prompt_logits:
            raise FtRuntimeException(
                ExceptionType.INVALID_PARAMS, "PD separation does not support prompt scoring"
            )
        if self.max_new_tokens <= 1:
            raise FtRuntimeException(
                ExceptionType.INVALID_PARAMS, "PD separation requires max_new_tokens > 1"
            )
        if not self.can_use_pd_separation:
            raise FtRuntimeException(
                ExceptionType.INVALID_PARAMS,
                "PD separation requires can_use_pd_separation=true; local decode is unsupported",
            )

    def normalize_bounds(
        self,
        *,
        max_seq_len: Optional[int] = None,
        prompt_len: int = 0,
    ) -> None:
        """Clamp oversized top_k and max_new_tokens against INT32_MAX and context limit."""
        GenerateConfigNormalizer.clamp_top_k(self)
        GenerateConfigNormalizer.clamp_max_new_tokens(
            self,
            max_seq_len=max_seq_len,
            prompt_len=prompt_len,
        )

    def validate(self) -> None:
        """Validate regular fields without preparing grammar.

        When ``return_prompt_logits`` is enabled, this normalizes
        ``max_new_tokens``, ``is_streaming``, ``reuse_cache``, and
        ``can_use_pd_separation`` in place.
        """
        try:
            self._validate_prefill_only()
            GenerateConfigNormalizer.validate_sampling_and_limits(self)
            check_with_info(
                is_union_positive_integer(self.top_k),
                f"top_k {self.top_k} is wrong data type",
            )
            check_with_info(
                is_union_positive_number(self.top_p),
                f"top_p {self.top_p} is wrong data type",
            )
            check_with_info(
                is_union_positive_integer(self.min_new_tokens),
                f"min_new_tokens {self.min_new_tokens} is wrong data type",
            )
            check_with_info(
                is_union_positive_number(self.repetition_penalty),
                f"repetition_penalty {self.repetition_penalty} is wrong data type",
            )
            check_with_info(
                is_union_number(self.presence_penalty),
                f"presence_penalty {self.presence_penalty} is wrong data type",
            )
            check_with_info(
                is_union_number(self.frequency_penalty),
                f"frequency_penalty {self.frequency_penalty} is wrong data type",
            )
            check_with_info(
                is_positive_integer(self.max_new_tokens),
                f"max_new_tokens {self.max_new_tokens} is wrong data type",
            )
            check_with_info(
                is_positive_integer(self.num_beams),
                f"num_beams {self.num_beams} is wrong data type",
            )
            check_with_info(
                is_list_positive_integer(self.variable_num_beams),
                f"variable_num_beams {self.variable_num_beams} is wrong data type",
            )
            check_with_info(
                is_positive_integer(self.num_return_sequences),
                f"num_return_sequences {self.num_return_sequences} is wrong data type",
            )
            check_with_info(
                isinstance(self.return_logprobs, bool),
                f"return_logprobs {self.return_logprobs} is wrong data type",
            )
            check_with_info(
                isinstance(self.top_logprobs, int)
                and not isinstance(self.top_logprobs, bool)
                and 0 <= self.top_logprobs <= 20,
                f"top_logprobs {self.top_logprobs} must be an integer between 0 and 20",
            )
            if not self.return_logprobs and self.top_logprobs > 0:
                raise ValueError("top_logprobs requires return_logprobs=true")
            if self.return_logprobs and self.thinking_mode == ThinkingMode.ADAPTIVE:
                raise ValueError("compact logprobs requires a fixed thinking mode")
            if self.return_logprobs and (
                self.has_num_beams() or self.num_return_sequences > 1
            ):
                raise ValueError(
                    "logprobs does not support beam search or num_return_sequences > 1"
                )
            check_with_info(
                is_union_positive_number(self.temperature),
                f"temperature {self.temperature} is wrong data type",
            )
            check_with_info(
                check_optional(is_union_positive_integer, self.no_repeat_ngram_size),
                f"no_repeat_ngram_size {self.no_repeat_ngram_size} is wrong data type",
            )
            check_with_info(
                check_optional(is_union_positive_integer, self.random_seed),
                f"random_seed {self.random_seed} is wrong data type",
            )
            check_with_info(
                check_optional(is_union_positive_number, self.top_p_decay),
                f"top_p_decay {self.top_p_decay} is wrong data type",
            )
            check_with_info(
                check_optional(is_union_positive_number, self.top_p_min),
                f"top_p_min {self.top_p_min} is wrong data type",
            )
            check_with_info(
                check_optional(is_union_positive_integer, self.top_p_reset_ids),
                f"top_p_reset_ids {self.top_p_reset_ids} is wrong data type",
            )
            check_with_info(
                check_optional(is_union_positive_integer, self.eos_token_id),
                f"eos_token_id {self.eos_token_id} is wrong data type",
            )
            check_with_info(
                check_optional(is_union_positive_integer, self.pad_token_id),
                f"pad_token_id {self.pad_token_id} is wrong data type",
            )
            check_with_info(
                check_optional(is_union_positive_integer, self.bos_token_id),
                f"bos_token_id {self.bos_token_id} is wrong data type",
            )
            check_with_info(
                is_list_positive_integer_list(self.stop_words_list),
                f"stop_words_list {self.stop_words_list} is wrong data type",
            )
            check_with_info(
                is_positive_integer(self.combo_token_size),
                f"combo_token_size {self.combo_token_size} is wrong data type",
            )
            check_with_info(
                is_list_positive_integer_list(self.banned_combo_token_ids),
                f"banned_combo_token_ids {self.banned_combo_token_ids} is wrong data type",
            )
            if self.combo_token_size > 0:
                check_with_info(
                    all(
                        len(combo) == self.combo_token_size
                        for combo in self.banned_combo_token_ids
                    ),
                    f"every item in banned_combo_token_ids must have length == combo_token_size {self.combo_token_size}",
                )
            check_with_info(
                is_union_positive_integer(self.sp_advice_prompt_token_ids),
                f"sp_advice_prompt_token_ids {self.sp_advice_prompt_token_ids} is wrong data type",
            )
            check_with_info(
                is_list_positive_integer(self.begin_think_token_ids),
                f"begin_think_token_ids {self.begin_think_token_ids} is wrong data type",
            )
            resolved_thinking_mode = self.thinking_mode
            if resolved_thinking_mode == ThinkingMode.UNSPECIFIED:
                resolved_thinking_mode = (
                    ThinkingMode.ENABLED
                    if self.in_think_mode
                    else ThinkingMode.DISABLED
                )
            if resolved_thinking_mode in (
                ThinkingMode.ADAPTIVE,
                ThinkingMode.ENABLED,
            ):
                check_with_info(
                    is_positive_integer(self.max_thinking_tokens),
                    f"max_thinking_tokens {self.max_thinking_tokens} is wrong data type",
                )
                check_with_info(
                    is_list_positive_integer(self.end_think_token_ids),
                    f"end_think_token_ids {self.end_think_token_ids} is wrong data type",
                )
            if resolved_thinking_mode == ThinkingMode.ADAPTIVE:
                check_with_info(
                    is_list_positive_integer(self.begin_think_token_ids),
                    f"begin_think_token_ids {self.begin_think_token_ids} is wrong data type",
                )
            calculate_loss_list = [0, 1, 2]
            check_with_info(
                self.calculate_loss in calculate_loss_list,
                f"calculate_loss {self.top_k} in generate_config can only be in {calculate_loss_list},"
                " but it's {self.calculate_loss}",
            )
            if self.return_prompt_logits:
                self.enforce_prompt_scoring_constraints()
                check_with_info(
                    0 < self.prompt_logits_top_k <= 1024,
                    f"prompt_logits_top_k must be in [1, 1024], got {self.prompt_logits_top_k}",
                )
                check_with_info(
                    self.num_return_sequences == 0 and self.num_beams <= 1,
                    "prompt scoring does not support num_return_sequences > 0 or beam search",
                )
                if self.prompt_logits_start >= 0 and self.prompt_logits_end >= 0:
                    check_with_info(
                        self.prompt_logits_start <= self.prompt_logits_end,
                        f"prompt_logits_start ({self.prompt_logits_start}) must <= prompt_logits_end ({self.prompt_logits_end})",
                    )
        except Exception as e:
            raise FtRuntimeException(ExceptionType.ERROR_INPUT_FORMAT_ERROR, str(e))

    def enforce_prompt_scoring_constraints(self):
        """Clamp config fields for prompt scoring mode. Call after setting return_prompt_logits=True."""
        self.max_new_tokens = 1
        self.is_streaming = False
        self.reuse_cache = False
        self.can_use_pd_separation = False
