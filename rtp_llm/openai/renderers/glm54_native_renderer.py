"""GLM Loop chat formatting with checkpoint-native image/video markers."""

import copy
import json
import re
from pathlib import Path
from uuid import uuid4

from rtp_llm.config.exceptions import ExceptionType, FtRuntimeException
from rtp_llm.config.glm54_image import image_detail_max_pixels
from rtp_llm.openai.api_datatype import ContentPart, ContentPartTypeEnum
from rtp_llm.openai.renderer_factory_register import register_renderer
from rtp_llm.openai.renderers.chatglm47_renderer import ChatGlm54TextRenderer
from rtp_llm.openai.renderers.custom_renderer import RenderedInputs
from rtp_llm.openai.renderers.llava_renderer import get_preprocess_config
from rtp_llm.ops import MMPreprocessConfig
from rtp_llm.utils.base_model_datatypes import MMUrlType


class Glm54NativeRenderer(ChatGlm54TextRenderer):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        with (Path(self.ckpt_path) / "config.json").open(encoding="utf-8") as f:
            config = json.load(f)
        self.media_tokens = {}
        for kind in ("image", "video"):
            ids = [
                config[f"{kind}_start_token_id"],
                config[f"{kind}_token_id"],
                config[f"{kind}_end_token_id"],
            ]
            if any(type(token) is not int or token < 0 for token in ids):
                raise ValueError("GLM media token IDs must be nonnegative integers")
            marker = self.tokenizer.decode(ids, skip_special_tokens=False)
            if self.tokenizer.encode(marker, add_special_tokens=False) != ids:
                raise ValueError("GLM tokenizer does not round-trip its media markers")
            self.media_tokens[kind] = marker

    def render_chat(self, request):
        request, prefix = self._split_native_partial(request)
        request = copy.deepcopy(request)
        marker_prefix = "__RTP_GLM_MEDIA_" + uuid4().hex + "_"
        pending = {}
        for message in request.messages:
            if not isinstance(message.content, list):
                continue
            rewritten = []
            for part in message.content:
                if part.type in (
                    ContentPartTypeEnum.text,
                    ContentPartTypeEnum.tool_reference,
                ):
                    rewritten.append(part)
                    continue
                if part.type not in (
                    ContentPartTypeEnum.image_url,
                    ContentPartTypeEnum.video_url,
                ):
                    raise FtRuntimeException(
                        ExceptionType.INVALID_PARAMS,
                        f"GLM Loop does not support {part.type.value} content",
                    )
                kind = (
                    "image" if part.type == ContentPartTypeEnum.image_url else "video"
                )
                media = getattr(part, kind + "_url")
                if media is None or not media.url:
                    raise FtRuntimeException(
                        ExceptionType.INVALID_PARAMS,
                        f"GLM {kind} input requires a nonempty URL",
                    )
                marker = marker_prefix + str(len(pending)) + "__"
                try:
                    config = (
                        get_preprocess_config(part.preprocess_config)
                        if part.preprocess_config is not None
                        else MMPreprocessConfig()
                    )
                    if kind == "image":
                        limit = image_detail_max_pixels(media.detail)
                        if limit > 0 and config.max_pixels <= 0:
                            config.max_pixels = limit
                except ValueError as error:
                    raise FtRuntimeException(
                        ExceptionType.INVALID_PARAMS, str(error)
                    ) from error
                pending[marker] = (kind, media.url, config)
                rewritten.append(
                    ContentPart(type=ContentPartTypeEnum.text, text=marker)
                )
            message.content = rewritten
        prompt = self._build_prompt(request)
        urls, kinds, configs = [], [], []

        def restore(match):
            item = pending.pop(match[0], None)
            if item is None:
                raise ValueError("GLM chat template repeated a media placeholder")
            kind, url, config = item
            urls.append(url)
            kinds.append(MMUrlType.IMAGE if kind == "image" else MMUrlType.VIDEO)
            configs.append(config)
            return self.media_tokens[kind]

        prompt = re.sub(re.escape(marker_prefix) + r"[0-9]+__", restore, prompt)
        if pending:
            raise ValueError("GLM chat template dropped a media placeholder")
        rendered = RenderedInputs(
            input_ids=self.tokenizer.encode(prompt),
            rendered_prompt=prompt,
            input_urls=urls,
            input_urls_type=kinds,
            preprocess_configs=configs,
        )
        return self._append_native_partial(rendered, prefix)


register_renderer("glm5_4_loop_vit", Glm54NativeRenderer)
