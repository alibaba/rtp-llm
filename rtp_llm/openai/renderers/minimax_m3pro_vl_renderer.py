import json
from pathlib import Path

from rtp_llm.config.exceptions import ExceptionType, FtRuntimeException
from rtp_llm.openai.api_datatype import ChatCompletionRequest, ContentPartTypeEnum
from rtp_llm.openai.renderer_factory_register import register_renderer
from rtp_llm.openai.renderers.basic_renderer import BasicRenderer
from rtp_llm.openai.renderers.custom_renderer import RenderedInputs
from rtp_llm.openai.renderers.llava_renderer import get_preprocess_config
from rtp_llm.ops import MMPreprocessConfig
from rtp_llm.utils.base_model_datatypes import MMUrlType


class MiniMaxM3ProVLRenderer(BasicRenderer):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        with (Path(self.ckpt_path) / "config.json").open(encoding="utf-8") as stream:
            config = json.load(stream)
        self.image_id = int(config.get("image_token_index", 200025))
        self.video_id = int(config.get("video_token_index", 200026))
        self.image_marker = self.tokenizer.decode([self.image_id], skip_special_tokens=False)
        self.video_marker = self.tokenizer.decode([self.video_id], skip_special_tokens=False)
        if (
            self.image_id == self.video_id
            or self.tokenizer.encode(self.image_marker, add_special_tokens=False) != [self.image_id]
            or self.tokenizer.encode(self.video_marker, add_special_tokens=False) != [self.video_id]
        ):
            raise ValueError("MiniMax M3 Pro VL requires distinct, single-token media markers")

    def render_chat(self, request: ChatCompletionRequest) -> RenderedInputs:
        messages = []
        expected_ids = []
        urls = []
        types = []
        preprocess = []
        for message in request.messages:
            if not isinstance(message.content, list):
                messages.append(message)
                continue
            chunks = []
            for part in message.content:
                if part.type == ContentPartTypeEnum.text and part.text is not None:
                    chunks.append(part.text)
                    continue
                if part.type == ContentPartTypeEnum.image_url and part.image_url:
                    media, media_type, token_id, marker = (
                        part.image_url, MMUrlType.IMAGE, self.image_id, self.image_marker
                    )
                elif part.type == ContentPartTypeEnum.video_url and part.video_url:
                    media, media_type, token_id, marker = (
                        part.video_url, MMUrlType.VIDEO, self.video_id, self.video_marker
                    )
                else:
                    raise FtRuntimeException(
                        ExceptionType.ERROR_INPUT_FORMAT_ERROR,
                        "MiniMax M3 Pro VL content requires text, image_url, or video_url",
                    )
                if not media.url:
                    raise FtRuntimeException(
                        ExceptionType.ERROR_INPUT_FORMAT_ERROR, "Empty media URL"
                    )
                chunks.append(marker)
                expected_ids.append(token_id)
                urls.append(media.url)
                types.append(media_type)
                preprocess.append(
                    get_preprocess_config(part.preprocess_config)
                    if part.preprocess_config
                    else MMPreprocessConfig()
                )
            messages.append(message.model_copy(update={"content": "".join(chunks)}))

        rendered = super().render_chat(request.model_copy(update={"messages": messages}))
        marker_ids = {self.image_id, self.video_id}
        actual_ids = [token_id for token_id in rendered.input_ids if token_id in marker_ids]
        if actual_ids != expected_ids:
            raise FtRuntimeException(
                ExceptionType.ERROR_INPUT_FORMAT_ERROR,
                "Rendered media placeholders differ from the request's image/video order",
            )
        if not urls:
            return rendered
        return RenderedInputs(
            input_ids=rendered.input_ids,
            rendered_prompt=rendered.rendered_prompt,
            input_urls=urls,
            input_urls_type=types,
            preprocess_configs=preprocess,
        )


register_renderer("minimax_m3pro_vl", MiniMaxM3ProVLRenderer)
