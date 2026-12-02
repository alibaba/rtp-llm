import time
from contextlib import aclosing
from typing import Any, AsyncGenerator, Callable, Literal

import torch
from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, StrictStr

from rtp_llm.config.generate_config import GenerateConfig, ThinkingMode
from rtp_llm.pipeline.pipeline import Pipeline
from rtp_llm.utils.base_model_datatypes import GenerateOutput


class TextCompletionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model: StrictStr
    prompt: StrictStr = Field(min_length=1)
    max_tokens: int = Field(default=16, strict=True, ge=1, le=2**31 - 1)
    temperature: float = Field(default=1.0, ge=0, le=2, allow_inf_nan=False)
    top_p: float = Field(default=1.0, gt=0, le=1, allow_inf_nan=False)
    stream: bool = False
    logprobs: int | None = Field(default=None, strict=True, ge=0, le=5)
    seed: int | None = Field(default=None, strict=True, ge=0, le=2**64 - 1)
    stop: StrictStr | list[StrictStr] | None = None
    n: Literal[1] = 1
    echo: Literal[False] = False

    def generate_config(self) -> GenerateConfig:
        stops = [self.stop] if isinstance(self.stop, str) else list(self.stop or ())
        return GenerateConfig(
            max_new_tokens=self.max_tokens,
            do_sample=self.temperature > 0,
            temperature=self.temperature or 1.0,
            top_p=self.top_p,
            is_streaming=self.stream,
            return_incremental=self.stream,
            return_logprobs=self.logprobs is not None,
            top_logprobs=self.logprobs or 0,
            random_seed=self.seed,
            stop_words_str=[stop for stop in stops if stop],
            thinking_mode=ThinkingMode.DISABLED,
        )


class CompletionLogprobs(BaseModel):
    tokens: list[str] = Field(default_factory=list)
    token_logprobs: list[FiniteFloat] = Field(default_factory=list)
    top_logprobs: list[dict[str, FiniteFloat]] = Field(default_factory=list)
    text_offset: list[int] = Field(default_factory=list)

    def extend(self, chunk: "CompletionLogprobs") -> None:
        self.tokens.extend(chunk.tokens)
        self.token_logprobs.extend(chunk.token_logprobs)
        self.top_logprobs.extend(chunk.top_logprobs)
        self.text_offset.extend(chunk.text_offset)


class TextCompletionChoice(BaseModel):
    text: str
    index: Literal[0] = 0
    logprobs: CompletionLogprobs | None = None
    finish_reason: Literal["stop", "length"] | None = None


class TextCompletionUsage(BaseModel):
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int


class TextCompletionResponse(BaseModel):
    id: str
    object: Literal["text_completion"] = "text_completion"
    created: int
    model: str
    choices: list[TextCompletionChoice]
    usage: TextCompletionUsage | None = None


def _completion_logprobs(
    output: GenerateOutput,
    output_ids: list[int],
    top_k: int,
    decode: Callable[[list[int]], str],
    text_offset: int,
) -> CompletionLogprobs | None:
    offset, count = output.logprobs_offset, output.logprobs_count
    if offset is None and count is None:
        offset, count = 0, len(output_ids)
    if (
        offset is None
        or count is None
        or offset < 0
        or count < 0
        or offset + count != len(output_ids)
    ):
        raise RuntimeError("completion logprobs must cover a suffix of the output chunk")
    if count == 0:
        return None

    selected = output.token_logprobs
    if (
        selected is None
        or not selected.is_floating_point()
        or selected.shape != (count,)
    ):
        raise RuntimeError("completion token logprobs do not match the output tokens")

    alternatives: list[dict[str, float]] = [{} for _ in range(count)]
    if top_k:
        ids, values = output.top_logprob_token_ids, output.top_logprobs
        if (
            ids is None
            or values is None
            or ids.dtype not in (torch.int32, torch.int64)
            or not values.is_floating_point()
            or ids.ndim != 2
            or values.shape != ids.shape
            or ids.size(0) != count
            or not 0 < ids.size(1) <= top_k
        ):
            raise RuntimeError("completion top logprobs do not match the output tokens")
        for target, row_ids, row_values in zip(
            alternatives, ids.tolist(), values.tolist()
        ):
            for token_id, value in zip(row_ids, row_values):
                token = decode([token_id])
                # The legacy JSON shape keys by decoded string. Distinct byte
                # tokens can decode to the same string, so retain the best score.
                if token not in target or value > target[token]:
                    target[token] = value

    tokens = [decode([token_id]) for token_id in output_ids[offset:]]
    offsets = []
    if offset:
        text_offset += len(decode(output_ids[:offset]).rstrip("\ufffd"))
    for token in tokens:
        offsets.append(text_offset)
        text_offset += len(token.rstrip("\ufffd"))
    return CompletionLogprobs(
        tokens=tokens,
        token_logprobs=selected.tolist(),
        top_logprobs=alternatives,
        text_offset=offsets,
    )


async def stream_text_completion(
    pipeline: Pipeline,
    request: TextCompletionRequest,
    request_id: int,
    model_name: str,
    **pipeline_kwargs: Any,
) -> AsyncGenerator[TextCompletionResponse, None]:
    config = request.generate_config()
    stream = pipeline.pipeline_async(
        prompt=request.prompt,
        request_id=request_id,
        generate_config=config,
        **pipeline_kwargs,
    )
    created = int(time.time())
    text_offset = 0
    max_seq_len = pipeline.backend_rpc_server_visitor.max_seq_len
    async with aclosing(stream):
        async for response in stream:
            (output,) = response.generate_outputs.generate_outputs
            (generated_text,) = response.generate_texts
            logprobs = (
                _completion_logprobs(
                    output,
                    output.output_ids.reshape(-1).tolist(),
                    config.top_logprobs,
                    pipeline.tokenizer.decode,
                    text_offset,
                )
                if config.return_logprobs
                else None
            )
            finish_reason = usage = None
            if output.finished:
                output_len = output.aux_info.output_len
                input_len = output.aux_info.input_len
                reached_limit = (
                    output_len >= request.max_tokens
                    or input_len + output_len >= max_seq_len
                )
                finish_reason = output.finish_reason or (
                    "length" if reached_limit else "stop"
                )
                if not request.stream:
                    usage = TextCompletionUsage(
                        prompt_tokens=input_len,
                        completion_tokens=output_len,
                        total_tokens=input_len + output_len,
                    )
            yield TextCompletionResponse(
                id=f"cmpl-{request_id}",
                created=created,
                model=model_name,
                choices=[
                    TextCompletionChoice(
                        text=generated_text, finish_reason=finish_reason, logprobs=logprobs
                    )
                ],
                usage=usage,
            )
            text_offset += len(generated_text)


async def collect_text_completion(
    responses: AsyncGenerator[TextCompletionResponse, None], *, stream: bool
) -> TextCompletionResponse:
    final = None
    text = []
    logprobs = None
    async for response in responses:
        final = response
        if stream:
            (choice,) = response.choices
            text.append(choice.text)
            if choice.logprobs is not None:
                if logprobs is None:
                    logprobs = CompletionLogprobs()
                logprobs.extend(choice.logprobs)

    if final is None or final.choices[0].finish_reason is None:
        raise RuntimeError("backend ended before the completion finished")
    if not stream:
        return final
    (choice,) = final.choices
    complete_choice = choice.model_copy(
        update={"text": "".join(text), "logprobs": logprobs}
    )
    return final.model_copy(update={"choices": [complete_choice]})
