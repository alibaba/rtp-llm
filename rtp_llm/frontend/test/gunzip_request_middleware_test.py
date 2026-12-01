import gzip
import unittest
from unittest.mock import patch

from rtp_llm.frontend.frontend_app import _GunzipRequestMiddleware


def _recv(msgs):
    q = list(msgs)

    async def receive():
        return q.pop(0) if q else {"type": "http.disconnect"}

    return receive


def _harness():
    calls, sent = [], []

    async def app(scope, receive, send):
        chunks = []
        while True:
            msg = await receive()
            if msg["type"] == "http.request":
                chunks.append(msg.get("body", b""))
            if not msg.get("more_body") or msg["type"] == "http.disconnect":
                break
        calls.append((scope, b"".join(chunks)))
        await send({"type": "http.response.start", "status": 200, "headers": []})

    async def send(msg):
        sent.append(msg)

    return _GunzipRequestMiddleware(app), calls, sent, send


class GunzipRequestMiddlewareTest(unittest.IsolatedAsyncioTestCase):
    async def test_streaming_multi_member_gzip_and_limits(self):
        mw, calls, _, send = _harness()
        plain = {"type": "http", "headers": [(b"content-type", b"application/json")]}
        await mw(plain, _recv([{"type": "http.request", "body": b"{}"}]), send)
        self.assertEqual(calls[0][1], b"{}")

        p1, p2 = b'{"prompt": "hello ', b'world"}'
        comp = gzip.compress(p1) + gzip.compress(p2)
        hdrs = [(b"Content-Encoding", b"deflate, GZip"), (b"Content-Length", b"1")]
        mid = len(comp) // 2
        m0 = {"type": "http.request", "body": comp[:mid], "more_body": True}
        m1 = {"type": "http.request", "body": comp[mid:]}
        await mw({"type": "http", "headers": hdrs}, _recv([m0, m1]), send)
        self.assertEqual(calls[1][1], p1 + p2)
        exp_h = [
            (b"content-encoding", b"deflate"),
            (b"content-length", str(len(p1 + p2)).encode()),
        ]
        self.assertEqual([(k.lower(), v) for k, v in calls[1][0]["headers"]], exp_h)

        scope = {"type": "http", "headers": [(b"content-encoding", b"gzip")]}
        cases = (
            ("MAX_COMPRESSED_BYTES", 8, gzip.compress(b"0123456789" * 4), 413),
            ("MAX_DECOMPRESSED_BYTES", 16, gzip.compress(b"x" * 64), 413),
            (None, None, b"not-gzip", 400),
            (None, None, gzip.compress(b"hello world")[:-4], 400),
        )
        for attr, lim, body, code in cases:
            mw, calls, sent, send = _harness()
            ctx = (
                patch.object(mw, attr, lim) if attr else patch.object(mw, "app", mw.app)
            )
            with ctx:
                await mw(scope, _recv([{"type": "http.request", "body": body}]), send)
            self.assertEqual((calls, sent[0]["status"]), ([], code))
        mw, calls, sent, send = _harness()
        await mw(scope, _recv([{"type": "http.disconnect"}]), send)
        self.assertEqual((calls, sent), ([], []))


if __name__ == "__main__":
    unittest.main()
