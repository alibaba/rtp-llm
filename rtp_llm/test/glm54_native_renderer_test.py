import unittest

from rtp_llm.openai.api_datatype import ChatCompletionRequest
from rtp_llm.openai.renderers.glm54_native_renderer import Glm54NativeRenderer
from rtp_llm.utils.base_model_datatypes import MMUrlType


class Glm54NativeRendererTest(unittest.TestCase):
    def renderer(self, transform=lambda text: text):
        renderer = object.__new__(Glm54NativeRenderer)
        renderer.media_tokens = {"image": "<is><i><ie>", "video": "<vs><v><ve>"}
        renderer.tokenizer = type(
            "Tokenizer", (), {"encode": staticmethod(lambda s: list(s.encode()))}
        )()
        renderer._build_prompt = lambda req: transform(
            "".join(p.text for m in req.messages for p in m.content)
        )
        return renderer

    def test_native_tool_json_matches_tokenizer_template(self):
        from transformers.utils.chat_template_utils import _compile_jinja_template

        from rtp_llm.openai.renderers.chatglm47_renderer import ChatGlm54TextRenderer

        template = (
            "{% for t in tools %}{% for k,v in t.function.items() %}"
            "{{ k }}={{ v|tojson(ensure_ascii=False) }};"
            "{% endfor %}{% endfor %}"
        )
        tools = [
            {
                "type": "function",
                "function": {
                    "description": 'quoted "value"\n中文',
                    "description_for_model": None,
                    "name": "lookup",
                    "parameters": {"type": "object", "properties": {}},
                },
            }
        ]
        request = ChatCompletionRequest.model_validate(
            {
                "messages": [{"role": "user", "content": "hello"}],
                "tools": tools,
            }
        )
        before = request.model_dump()
        renderer = object.__new__(ChatGlm54TextRenderer)
        renderer.chat_template = template
        expected = _compile_jinja_template(template).render(tools=tools)
        self.assertEqual(renderer._build_prompt(request), expected)
        self.assertEqual(request.model_dump(), before)
        self.assertIsNone(request.chat_template_kwargs)
        self.assertEqual(
            renderer._build_prompt(request.model_copy(deep=True)), expected
        )

    def test_native_deferred_tool_is_not_rendered_early(self):
        from rtp_llm.openai.renderers.chatglm47_renderer import ChatGlm54TextRenderer

        request = ChatCompletionRequest.model_validate(
            {
                "messages": [{"role": "user", "content": "hello"}],
                "tools": [
                    {
                        "type": "function",
                        "function": {
                            "description": "load later",
                            "name": "hidden_tool",
                            "parameters": {},
                            "defer_loading": True,
                        },
                    }
                ],
            }
        )
        renderer = object.__new__(ChatGlm54TextRenderer)
        renderer.chat_template = (
            "{% for t in tools %}"
            "{% if not t.function.defer_loading %}{{ t.function.name }}{% endif %}"
            "{% endfor %}"
        )
        self.assertEqual(renderer._build_prompt(request), "")
        request.tools[0].function.defer_loading = False
        self.assertEqual(renderer._build_prompt(request), "hidden_tool")

    def test_native_tool_reference_reaches_checkpoint_template(self):
        request = ChatCompletionRequest.model_validate(
            {
                "messages": [
                    {
                        "role": "tool",
                        "content": [
                            {"type": "tool_reference", "name": "deferred_lookup"}
                        ],
                    }
                ],
            }
        )
        renderer = self.renderer()
        renderer._build_prompt = lambda req: req.messages[0].content[0].name
        output = renderer.render_chat(request)
        self.assertEqual(output.rendered_prompt, "deferred_lookup")
        self.assertEqual(output.multimodal_inputs, [])
        from rtp_llm.openai.openai_endpoint import OpenaiEndpoint

        endpoint = object.__new__(OpenaiEndpoint)
        endpoint._glm_loop_checkpoint = True
        endpoint._glm_loop_native_vit = False
        endpoint.model_type = "glm5_4_loop"
        endpoint.chat_renderer = renderer
        self.assertEqual(
            endpoint.render_chat(request).rendered_prompt, "deferred_lookup"
        )
        endpoint._glm_loop_native_vit = True
        endpoint.template_renderer = renderer
        request.user_template = "custom tool-reference template"
        self.assertEqual(
            endpoint.render_chat(request).rendered_prompt, "deferred_lookup"
        )
        self.assertEqual(request.messages[0].content[0].name, "deferred_lookup")
        with self.assertRaisesRegex(ValueError, "nonempty name"):
            ChatCompletionRequest.model_validate(
                {
                    "messages": [
                        {"role": "tool", "content": [{"type": "tool_reference"}]}
                    ],
                }
            )

    def request(self):
        return ChatCompletionRequest.model_validate(
            {
                "model": "glm",
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "compare "},
                            {
                                "type": "image_url",
                                "image_url": {"url": "https://example.test/a.jpg"},
                            },
                            {"type": "text", "text": " with "},
                            {
                                "type": "video_url",
                                "video_url": {"url": "https://example.test/b.mp4"},
                            },
                        ],
                    }
                ],
            }
        )

    def test_detail_respects_explicit_resolution_in_both_apis(self):
        from rtp_llm.dash_sc.codec import DashScParameterError, _extract_per_part_config

        for detail, explicit, expected in (
            ("low", None, 512 * 512),
            ("low", 65536, 65536),
            ("high", None, -1),
            ("auto", None, -1),
        ):
            with self.subTest(detail=detail, explicit=explicit):
                raw = self.request().model_dump()
                image = raw["messages"][0]["content"][1]
                image["image_url"]["detail"] = detail
                if explicit:
                    image["preprocess_config"] = {"max_pixels": explicit}
                rendered = self.renderer().render_chat(
                    ChatCompletionRequest.model_validate(raw)
                )
                self.assertEqual(
                    rendered.multimodal_inputs[0].mm_preprocess_config.max_pixels,
                    expected,
                )
                config = _extract_per_part_config(image, MMUrlType.IMAGE, "glm_5")
                self.assertEqual(config.get("max_pixels", -1), expected)
        with self.assertRaises(DashScParameterError):
            _extract_per_part_config({"detail": "unknown"}, MMUrlType.IMAGE, "glm_5")

    def test_endpoint_reports_invalid_media_as_request_errors(self):
        from rtp_llm.config.exceptions import ExceptionType, FtRuntimeException
        from rtp_llm.openai.openai_endpoint import OpenaiEndpoint

        endpoint = object.__new__(OpenaiEndpoint)
        endpoint.model_type = "glm5_4_loop_vit"
        endpoint._glm_loop_checkpoint = True
        endpoint._glm_loop_native_vit = True
        endpoint.chat_renderer = self.renderer()
        image = {"type": "image_url", "image_url": {"url": "https://example.test/i"}}
        parts = [
            {"type": "image_url"},
            {"type": "image_url", "image_url": {"url": ""}},
            {**image, "image_url": {**image["image_url"], "detail": "unknown"}},
            {"type": "audio_url", "audio_url": {"url": "https://example.test/a"}},
            {**image, "preprocess_config": {"max_pixels": 2**31}},
            {**image, "preprocess_config": {"mm_timeout_ms": -(2**31) - 1}},
        ]
        for crop in ("a:0:1:1", "0:0:1", "0:0:1:1:1:0"):
            parts.append({**image, "preprocess_config": {"crop_positions": crop}})
        for part in parts:
            with self.subTest(part=part):
                request = ChatCompletionRequest.model_validate(
                    {"messages": [{"role": "user", "content": [part]}]}
                )
                with self.assertRaises(FtRuntimeException) as raised:
                    endpoint.render_chat(request)
                self.assertEqual(
                    raised.exception.exception_type, ExceptionType.INVALID_PARAMS
                )

    def test_mixed_media_rendering_keeps_order_and_request(self):
        request = self.request()
        before = request.model_dump()
        output = self.renderer().render_chat(request)
        self.assertEqual(output.rendered_prompt, "compare <is><i><ie> with <vs><v><ve>")
        self.assertEqual(
            [x.url for x in output.multimodal_inputs],
            ["https://example.test/a.jpg", "https://example.test/b.mp4"],
        )
        self.assertEqual(
            [x.mm_type for x in output.multimodal_inputs],
            [MMUrlType.IMAGE, MMUrlType.VIDEO],
        )
        self.assertEqual(request.model_dump(), before)

    def test_endpoint_rejects_partial_media_before_mutating_messages(self):
        from rtp_llm.openai.openai_endpoint import FtRuntimeException, OpenaiEndpoint

        endpoint = object.__new__(OpenaiEndpoint)
        endpoint._glm_loop_checkpoint = True
        endpoint._glm_loop_native_vit = True
        endpoint.chat_renderer = object()
        request = self.request()
        request.messages[-1].partial = True
        before = request.model_dump()
        with self.assertRaisesRegex(FtRuntimeException, "partial"):
            endpoint.render_chat(request)
        self.assertEqual(request.model_dump(), before)

    def test_endpoint_rejects_custom_template_without_dropping_media(self):
        from rtp_llm.openai.openai_endpoint import FtRuntimeException, OpenaiEndpoint

        endpoint = object.__new__(OpenaiEndpoint)
        endpoint._glm_loop_checkpoint = True
        endpoint._glm_loop_native_vit = True
        request = self.request()
        request.user_template = "{{ messages[-1].content }}"
        with self.assertRaisesRegex(FtRuntimeException, "user_template"):
            endpoint.render_chat(request)

    def test_template_cannot_drop_or_duplicate_media(self):
        for transform in (lambda text: "empty", lambda text: text + text):
            with self.assertRaises(ValueError):
                self.renderer(transform).render_chat(self.request())

    def test_template_reordering_reorders_media_urls(self):
        output = self.renderer(
            lambda text: " with ".join(reversed(text.split(" with ")))
        ).render_chat(self.request())
        self.assertEqual(
            [x.url for x in output.multimodal_inputs],
            ["https://example.test/b.mp4", "https://example.test/a.jpg"],
        )


if __name__ == "__main__":
    unittest.main()
