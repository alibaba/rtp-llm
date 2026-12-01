"""Timing configuration shared with Java Mock for text Prefill replay."""

import ast
import math
import operator
import os
from dataclasses import dataclass
from functools import lru_cache
from typing import Mapping, Sequence

_BINARY = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
}
_UNARY = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_FUNCTIONS = {
    "abs": (abs, 1),
    "exp": (math.exp, 1),
    "log": (math.log, 1),
    "sqrt": (math.sqrt, 1),
    "max": (max, 2),
    "min": (min, 2),
    "pow": (math.pow, 2),
}
_REQUEST_VARIABLES = (
    "inputTokens",
    "hitCacheTokens",
    "computeTokens",
    "hasHitCache",
    "outputTokens",
    "generatedTokens",
    "contextTokens",
    "stepTokens",
    "priority",
    "imageCount",
    "imagePixels",
)
_BATCH_VARIABLES = {"batchSize"} | {
    prefix + name[0].upper() + name[1:]
    for prefix in ("total", "max")
    for name in _REQUEST_VARIABLES
}


@dataclass(frozen=True)
class PrefillWork:
    """A member of the actual scheduled batch, with the resolved prefix hit."""

    input_tokens: int
    hit_cache_tokens: int
    output_tokens: int
    step_tokens: int
    priority: int

    def formula_variables(self):
        if not 0 <= self.hit_cache_tokens <= self.input_tokens:
            raise ValueError("Prefill cache hit must be within the input token count")
        if self.output_tokens < 0 or self.step_tokens < 0:
            raise ValueError("Prefill token counts must be nonnegative")
        return {
            "inputTokens": self.input_tokens,
            "hitCacheTokens": self.hit_cache_tokens,
            "computeTokens": self.input_tokens - self.hit_cache_tokens,
            "hasHitCache": int(self.hit_cache_tokens > 0),
            "outputTokens": self.output_tokens,
            "generatedTokens": 0,
            "contextTokens": self.input_tokens,
            "stepTokens": self.step_tokens,
            "priority": self.priority,
            "imageCount": 0,
            "imagePixels": 0,
        }


@dataclass(frozen=True)
class MockPrefillTiming:
    expression: ast.expr
    overhead_ms: int

    @classmethod
    def from_env(cls, env: Mapping[str, str]):
        enabled = env.get("RTP_LLM_MOCK_ENGINE", "0")
        if enabled not in ("0", "1"):
            raise ValueError("RTP_LLM_MOCK_ENGINE must be 0 or 1")
        if enabled == "0":
            return None
        expression = env.get("MOCK_COMPUTE_FORWARD_EXPRESSION", "").strip()
        if not 0 < len(expression) <= 32768:
            raise ValueError(
                "MOCK_COMPUTE_FORWARD_EXPRESSION must contain 1..32768 characters"
            )
        try:
            parsed = ast.parse(expression, mode="eval").body
        except (SyntaxError, RecursionError) as error:
            raise ValueError("Invalid MOCK_COMPUTE_FORWARD_EXPRESSION") from error
        _validate(parsed, inside_sum=False)
        overhead_text = env.get("MOCK_ENGINE_PREFILL_OVERHEAD_MS", "0")
        try:
            overhead = int(overhead_text)
        except ValueError as error:
            raise ValueError(
                "MOCK_ENGINE_PREFILL_OVERHEAD_MS must be an integer"
            ) from error
        if not 0 <= overhead <= 2**31 - 1:
            raise ValueError(
                "MOCK_ENGINE_PREFILL_OVERHEAD_MS must be in [0, 2147483647]"
            )
        for name in ("STDDEV_MS", "STDDEV_RATIO"):
            key = "MOCK_COMPUTE_FORWARD_NOISE_" + name
            if float(env.get(key, "0")) != 0:
                raise ValueError(f"{key} requires a supported Forward noise model")
        return cls(parsed, overhead)

    def forward_ms(self, batch: Sequence[PrefillWork]) -> float:
        if not batch:
            raise ValueError("Forward requires a nonempty Prefill batch")
        rows = [request.formula_variables() for request in batch]
        batch_variables = {"batchSize": len(rows)}
        for name in _REQUEST_VARIABLES:
            values = [row[name] for row in rows]
            suffix = name[0].upper() + name[1:]
            batch_variables["total" + suffix] = sum(values)
            batch_variables["max" + suffix] = max(values)
        try:
            value = _evaluate(self.expression, batch_variables, rows)
        except (OverflowError, ZeroDivisionError, ValueError) as error:
            raise ValueError(
                "Mock Forward formula cannot evaluate the Prefill batch"
            ) from error
        if not math.isfinite(value) or not 0 <= value * 1e6 < (2**63 - 1) / 4:
            raise ValueError(
                "Mock Forward formula must yield finite, nonnegative milliseconds"
            )
        return value


@lru_cache(maxsize=1)
def _native_mock_timing():
    timing = MockPrefillTiming.from_env(os.environ)
    if timing is None:
        raise RuntimeError("Native Mock Prefill requires RTP_LLM_MOCK_ENGINE=1")
    return timing


def estimate_native_forward_ms(batch):
    """Called by the native executor with integer fields for each scheduled member."""
    return _native_mock_timing().forward_ms([PrefillWork(*member) for member in batch])


def _validate(node, inside_sum):
    variables = _REQUEST_VARIABLES if inside_sum else _BATCH_VARIABLES
    if isinstance(node, ast.Name) and node.id in variables:
        return
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        try:
            if math.isfinite(float(node.value)):
                return
        except OverflowError:
            pass
    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY:
        _validate(node.left, inside_sum)
        _validate(node.right, inside_sum)
        return
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY:
        _validate(node.operand, inside_sum)
        return
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and not node.keywords
    ):
        name = node.func.id
        if name == "sum" and not inside_sum and len(node.args) == 1:
            _validate(node.args[0], inside_sum=True)
            return
        if name in _FUNCTIONS and len(node.args) == _FUNCTIONS[name][1]:
            for argument in node.args:
                _validate(argument, inside_sum)
            return
    raise ValueError(
        f"Unsupported Mock Forward formula syntax or variable: {ast.unparse(node)}"
    )


def _evaluate(node, variables, batch_rows):
    if isinstance(node, ast.Constant):
        return float(node.value)
    if isinstance(node, ast.Name):
        return float(variables[node.id])
    if isinstance(node, ast.BinOp):
        return _BINARY[type(node.op)](
            _evaluate(node.left, variables, batch_rows),
            _evaluate(node.right, variables, batch_rows),
        )
    if isinstance(node, ast.UnaryOp):
        return _UNARY[type(node.op)](_evaluate(node.operand, variables, batch_rows))
    if node.func.id == "sum":
        return sum(_evaluate(node.args[0], row, ()) for row in batch_rows)
    function, _ = _FUNCTIONS[node.func.id]
    return function(*(_evaluate(arg, variables, batch_rows) for arg in node.args))
