import asyncio
import math
import unittest
from types import SimpleNamespace

import torch

from rtp_llm.config.generate_config import GenerateConfig
from rtp_llm.config.py_config_modules import GenerateEnvConfig
from rtp_llm.openai import api_datatype as ad
from rtp_llm.openai.renderers import custom_renderer as cr
from rtp_llm.openai.renderers.reasoning_tool_base_renderer import (
    ReasoningToolBaseRenderer,
)
from rtp_llm.utils.base_model_datatypes import AuxInfo, GenerateOutput, GenerateOutputs


class _Tok:
    def __init__(self, m):
        self.m = m

    def decode(self, tids):
        try:
            ids = iter(tids)
        except TypeError:
            ids = (tids,)
        raw = [self.m[int(i)] for i in ids]
        if raw and type(raw[0]) is bytes:
            return b"".join(raw).decode("utf-8", errors="replace")
        return "".join(raw)


class _ReasonRenderer(ReasoningToolBaseRenderer):
    def _setup_chat_template(self):
        self.chat_template = "test"


def _out(tids, probs):
    aux = AuxInfo(input_len=4, output_len=len(tids), reuse_len=0)
    t, p = torch.tensor(tids), torch.tensor(probs, dtype=torch.float32)
    return GenerateOutput(output_ids=t, all_probs=p, aux_info=aux)


async def _run(r, chunks, sids, sstrs, *, exp_prob=None):
    msg = ad.ChatMessage(role=ad.RoleEnum.user, content="x")
    req = ad.ChatCompletionRequest(messages=[msg], stream=True, logprobs=True)
    req.top_logprobs, req.enable_thinking = 0, False
    cfg = GenerateConfig(max_new_tokens=32, is_streaming=True)
    cfg.stop_words_list, cfg.stop_words_str = sids, sstrs

    async def outs():
        for toks in chunks:
            await asyncio.sleep(0)
            rows = [[float(i == t) for i in range(10)] for t in toks]
            yield GenerateOutputs(generate_outputs=[_out(toks, rows)])

    cs = [
        c async for x in r.render_response_stream(outs(), req, cfg) for c in x.choices
    ]
    assert cs[-1].finish_reason == ad.FinisheReason.stop
    txt = "".join(c.delta.content or "" for c in cs)
    lps = [c.logprobs.content for c in cs if c.logprobs and c.logprobs.content]
    lp = "".join(p.token for row in lps for p in row)
    assert lp == (txt if exp_prob is None else exp_prob), (lp, txt, exp_prob)
    return txt


class MtpLogprobsRendererTest(unittest.IsolatedAsyncioTestCase):
    async def test_mtp_frames_and_stop_words_preserve_original_logprobs(self):
        tok = _Tok({1: "A", 2: "B", 3: "S", 4: "T", 5: "OP", 6: " STOP", 9: "<eos>"})
        rp = cr.RendererParams("test", 128, 9, [[3, 4, 5]])
        rc = cr.CustomChatRenderer(tok, rp, GenerateEnvConfig())
        rr = _ReasonRenderer(tok, rp, GenerateEnvConfig())
        for r in (rc, rr):
            st = cr.StreamStatus(SimpleNamespace(logprobs=True, top_logprobs=2))
            for tid, p in ((1, 0.7), (2, 0.85)):
                row = [0.05, 0.7 if tid == 1 else 0.1, 0.85 if tid == 2 else 0.1]
                out = _out([tid], [row])
                st.update_output(out, lambda _a, _b: None, lambda ids, _d: ids)
                lp = await r._generate_log_probs(st, out)
                self.assertAlmostEqual(lp[0].logprob, math.log(p), places=5)
                deltas = [cr.OutputDelta(lp[0].token, lp, 4, 1, 0)]
                resp = await r._generate_stream_response(deltas, [cr.ThinkStatus()])
                self.assertEqual(resp.choices[0].logprobs.content, lp)

        r1 = await _run(rc, [[1, 6]], [[3, 4, 5], [6]], ["STOP"], exp_prob="A")
        self.assertEqual(r1, "A ")
        self.assertEqual(await _run(rr, [[1, 3], [4], [1], [9]], [], ["STOP"]), "ASTA")
        utf = _Tok({1: b"A", 2: b"\xe4", 3: b"\xbd", 4: b"\xa0", 5: b"STOP"})
        ru = _ReasonRenderer(utf, rp, GenerateEnvConfig())
        u = await _run(
            ru, [[1, 2], [3], [4, 5]], [], ["STOP"], exp_prob="A\ufffd\ufffd\ufffd"
        )
        self.assertEqual(u, "A你")


if __name__ == "__main__":
    unittest.main()
