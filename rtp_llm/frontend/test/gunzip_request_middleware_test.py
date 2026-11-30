import gzip
import unittest
from unittest.mock import patch

from rtp_llm.frontend.frontend_app import _GunzipRequestMiddleware


class GunzipRequestMiddlewareTest(unittest.IsolatedAsyncioTestCase):
    @staticmethod
    def _make_harness():
        downstream_calls = []
        sent_messages = []

        async def app(scope, receive, send):
            chunks = []
            while True:
                msg = await receive()
                if msg["type"] == "http.request":
                    chunks.append(msg.get("body", b""))
                    if not msg.get("more_body", False):
                        break
                elif msg["type"] == "http.disconnect":
                    break
            downstream_calls.append((scope, b"".join(chunks)))
            await send({"type": "http.response.start", "status": 200, "headers": []})
            await send({"type": "http.response.body", "body": b"ok"})

        async def send(message):
            sent_messages.append(message)

        return _GunzipRequestMiddleware(app), downstream_calls, sent_messages, send

    @staticmethod
    def _make_receive(messages):
        queue = list(messages)

        async def receive():
            if queue:
                return queue.pop(0)
            return {"type": "http.disconnect"}

        return receive

    async def test_non_http_and_non_gzip_passthrough(self):
        mw, calls, _, send = self._make_harness()

        lifespan_scope = {"type": "lifespan"}
        await mw(lifespan_scope, self._make_receive([]), send)
        self.assertEqual(len(calls), 1)
        self.assertIs(calls[0][0], lifespan_scope)

        plain_scope = {
            "type": "http",
            "headers": [(b"content-type", b"application/json")],
        }
        await mw(
            plain_scope,
            self._make_receive(
                [{"type": "http.request", "body": b"{}", "more_body": False}]
            ),
            send,
        )
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[1][1], b"{}")

    async def test_streaming_multi_member_gzip_and_header_stripping(self):
        mw, calls, _, send = self._make_harness()
        part1 = b'{"prompt": "hello '
        part2 = b'world"}'
        compressed = gzip.compress(part1) + gzip.compress(part2)
        # Split across arbitrary compressed boundaries (even across member boundary).
        mid = len(compressed) // 2
        messages = [
            {"type": "http.request", "body": compressed[:mid], "more_body": True},
            {"type": "http.request", "body": compressed[mid:], "more_body": False},
        ]
        scope = {
            "type": "http",
            "headers": [
                (b"Content-Encoding", b"deflate, GZip"),
                (b"Content-Length", str(len(compressed)).encode("ascii")),
                (b"X-Custom", b"keep"),
            ],
        }
        await mw(scope, self._make_receive(messages), send)

        self.assertEqual(len(calls), 1)
        new_scope, body = calls[0]
        self.assertEqual(body, part1 + part2)
        header_map = [(k.lower(), v) for k, v in new_scope["headers"]]
        self.assertEqual(
            header_map,
            [
                (b"content-encoding", b"deflate"),
                (b"x-custom", b"keep"),
                (b"content-length", str(len(part1 + part2)).encode("ascii")),
            ],
        )

        # Single gzip encoding header is removed completely.
        stripped = _GunzipRequestMiddleware._strip_gzip_content_encoding(
            [(b"Content-Encoding", b"gzip"), (b"Host", b"localhost")], 42
        )
        self.assertEqual(
            stripped, [(b"Host", b"localhost"), (b"content-length", b"42")]
        )

    async def test_empty_gzip_body_succeeds(self):
        mw, calls, _, send = self._make_harness()
        scope = {"type": "http", "headers": [(b"content-encoding", b"gzip")]}
        await mw(
            scope,
            self._make_receive(
                [{"type": "http.request", "body": b"", "more_body": False}]
            ),
            send,
        )
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0][1], b"")

    async def test_413_on_compressed_and_decompressed_and_flush_overflow(self):
        # 1) Exceeds MAX_COMPRESSED_BYTES.
        mw, calls, sent, send = self._make_harness()
        mw.MAX_COMPRESSED_BYTES = 16
        payload = gzip.compress(b"0123456789" * 10)
        scope = {"type": "http", "headers": [(b"content-encoding", b"gzip")]}
        await mw(
            scope,
            self._make_receive(
                [{"type": "http.request", "body": payload, "more_body": False}]
            ),
            send,
        )
        self.assertEqual(calls, [])
        self.assertEqual(sent[0]["status"], 413)

        # 2) Exceeds MAX_DECOMPRESSED_BYTES during streaming decompress.
        mw2, calls2, sent2, send2 = self._make_harness()
        mw2.MAX_DECOMPRESSED_BYTES = 32
        payload2 = gzip.compress(b"x" * 100)
        await mw2(
            scope,
            self._make_receive(
                [{"type": "http.request", "body": payload2, "more_body": False}]
            ),
            send2,
        )
        self.assertEqual(calls2, [])
        self.assertEqual(sent2[0]["status"], 413)

        # 3) Exceeds MAX_DECOMPRESSED_BYTES on final decomp.flush().
        class _FlushOverflowDecomp:
            eof = True
            unused_data = b""

            def decompress(self, _buf, _max_length):
                return b"a" * 8

            def flush(self):
                return b"b" * 8

        mw3, calls3, sent3, send3 = self._make_harness()
        mw3.MAX_DECOMPRESSED_BYTES = 10
        with patch(
            "rtp_llm.frontend.frontend_app.zlib.decompressobj",
            return_value=_FlushOverflowDecomp(),
        ):
            await mw3(
                scope,
                self._make_receive(
                    [{"type": "http.request", "body": b"dummy", "more_body": False}]
                ),
                send3,
            )
        self.assertEqual(calls3, [])
        self.assertEqual(sent3[0]["status"], 413)

    async def test_400_on_corrupt_or_truncated_gzip_and_disconnect_aborts(self):
        scope = {"type": "http", "headers": [(b"content-encoding", b"gzip")]}

        # Corrupt bytes -> 400
        mw1, calls1, sent1, send1 = self._make_harness()
        await mw1(
            scope,
            self._make_receive(
                [{"type": "http.request", "body": b"not-gzip", "more_body": False}]
            ),
            send1,
        )
        self.assertEqual(calls1, [])
        self.assertEqual(sent1[0]["status"], 400)

        # Truncated gzip stream -> 400 (EOFError)
        mw2, calls2, sent2, send2 = self._make_harness()
        trunc = gzip.compress(b"hello world")[:-4]
        await mw2(
            scope,
            self._make_receive(
                [{"type": "http.request", "body": trunc, "more_body": False}]
            ),
            send2,
        )
        self.assertEqual(calls2, [])
        self.assertEqual(sent2[0]["status"], 400)

        # http.disconnect -> exits cleanly without calling app or send.
        mw3, calls3, sent3, send3 = self._make_harness()
        await mw3(
            scope,
            self._make_receive([{"type": "http.disconnect"}]),
            send3,
        )
        self.assertEqual(calls3, [])
        self.assertEqual(sent3, [])


if __name__ == "__main__":
    unittest.main()
