"""Real Hy4-flash-FP8 ViT separation + attention kernel verification on GPU."""

import base64
import io
import os
import tempfile
import time
import unittest
from concurrent import futures
from unittest.mock import AsyncMock, patch

import grpc
import torch
from PIL import Image


class Hy4VisionAttentionCudaKernelTest(unittest.TestCase):
    """Verify fast attention backends match eager math on CUDA for head_dim=72."""

    def test_sdpa_and_flash_attn_match_eager(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA unavailable")

        from rtp_llm.multimodal.multimodal_mixins.hy4flash.hy4flash_vision import (
            Hy4VisionAttention,
        )

        torch.manual_seed(0)
        attn = (
            Hy4VisionAttention({"hidden_size": 1152, "num_attention_heads": 16})
            .to(device="cuda:0", dtype=torch.bfloat16)
            .eval()
        )
        cu_seqlens = torch.tensor([0, 1024, 11776], dtype=torch.int32, device="cuda:0")
        hidden = torch.randn(1, 11776, 1152, device="cuda:0", dtype=torch.bfloat16)

        with torch.inference_mode():

            def _run_eager():
                q = (
                    attn.q_proj(hidden)
                    .view(1, 11776, 16, 72)
                    .transpose(1, 2)
                    .contiguous()
                )
                k = (
                    attn.k_proj(hidden)
                    .view(1, 11776, 16, 72)
                    .transpose(1, 2)
                    .contiguous()
                )
                v = (
                    attn.v_proj(hidden)
                    .view(1, 11776, 16, 72)
                    .transpose(1, 2)
                    .contiguous()
                )
                chunks = [
                    attn._eager_attention(qs, ks, vs)
                    for qs, ks, vs in zip(
                        torch.split(q, [1024, 10752], dim=2),
                        torch.split(k, [1024, 10752], dim=2),
                        torch.split(v, [1024, 10752], dim=2),
                    )
                ]
                return attn.o_proj(torch.cat(chunks, dim=1).reshape(1, 11776, -1))

            # Warmup both eager and production SDPA paths.
            _ = _run_eager()
            _ = attn(hidden, cu_seqlens)
            torch.cuda.synchronize()

            t0 = time.perf_counter()
            eager_out = _run_eager()
            torch.cuda.synchronize()
            eager_ms = (time.perf_counter() - t0) * 1000.0

            t1 = time.perf_counter()
            actual_out = attn(hidden, cu_seqlens)
            torch.cuda.synchronize()
            sdpa_ms = (time.perf_counter() - t1) * 1000.0

            # Also check uniform-frame video (16 x 1024) through attn.forward().
            cu_vid = torch.arange(
                0, 17 * 1024, 1024, dtype=torch.int32, device="cuda:0"
            )
            hid_vid = torch.randn(
                1, 16 * 1024, 1152, device="cuda:0", dtype=torch.bfloat16
            )
            _ = attn(hid_vid, cu_vid)
            torch.cuda.synchronize()
            tv1 = time.perf_counter()
            vid_out = attn(hid_vid, cu_vid)
            torch.cuda.synchronize()
            batched_vid_ms = (time.perf_counter() - tv1) * 1000.0

        sdpa_diff = float((actual_out - eager_out).abs().max().item())
        print(
            f"[HY4_ATTN_BENCH] warm_mixed: eager_ms={eager_ms:.2f} forward_ms={sdpa_ms:.2f} "
            f"max_diff={sdpa_diff:.5f} | warm_vid_16x1024_forward_ms={batched_vid_ms:.2f} "
            f"vid_shape={tuple(vid_out.shape)}",
            flush=True,
        )
        self.assertLess(sdpa_diff, 5e-2)


class Hy4FlashRealCheckpointVitSeparationTest(unittest.IsolatedAsyncioTestCase):
    """Real Hy4-flash-FP8 ViT + MMProcessEngine + gRPC GetMultimodalHashes + Frontend routing."""

    async def test_real_checkpoint_hashes_routing_and_remote_embedding(self):
        from rtp_llm.config.engine_config import EngineConfig
        from rtp_llm.config.generate_config import GenerateConfig, RoleAddr, RoleType
        from rtp_llm.cpp.model_rpc.model_rpc_client import (
            iter_multimodal_inputs,
            multimodal_cache_keys,
        )
        from rtp_llm.cpp.model_rpc.proto.model_rpc_service_pb2 import MultimodalInputsPB
        from rtp_llm.cpp.model_rpc.proto.model_rpc_service_pb2_grpc import (
            MultimodalRpcServiceStub,
            add_MultimodalRpcServiceServicer_to_server,
        )
        from rtp_llm.frontend.tokenizer_factory.tokenizers import BaseTokenizer
        from rtp_llm.model_factory import ModelFactory
        from rtp_llm.multimodal.multimodal_mixin_factory import MultimodalMixinFactory
        from rtp_llm.openai.api_datatype import (
            ChatCompletionRequest,
            ChatMessage,
            ContentPart,
            ContentPartTypeEnum,
            ImageURL,
            RoleEnum,
        )
        from rtp_llm.openai.renderers.custom_renderer import RendererParams
        from rtp_llm.openai.renderers.hy4flash_renderer import Hy4FlashRenderer
        from rtp_llm.server.backend_rpc_server_visitor import (
            create_backend_rpc_server_visitor,
        )
        from rtp_llm.server.master_client import FlexlbResponse, MasterClient
        from rtp_llm.server.server_args import server_args
        from rtp_llm.server.vit_rpc_server import MultimodalRpcServer
        from rtp_llm.utils.base_model_datatypes import GenerateInput
        from rtp_llm.utils.grpc_util import trans_tensor

        ckpt = os.environ.get(
            "HY4FLASH_CKPT_PATH",
            "/mnt/fuse/smoke-test/hf/Tencent-Hunyuan--Hy4-flash-FP8--02b4409ce1b001a6fea1cf13f58b7b84be00c1eb",
        )
        if not os.path.isdir(ckpt) or not torch.cuda.is_available():
            self.skipTest(f"{ckpt} or CUDA unavailable")

        vit_env = {
            "MODEL_TYPE": "hy_v4_flash",
            "CHECKPOINT_PATH": ckpt,
            "TOKENIZER_PATH": ckpt,
            "ACT_TYPE": "BF16",
            "VIT_SEPARATION": "1",
            "TP_SIZE": "1",
            "DP_SIZE": "1",
            "WORLD_SIZE": "1",
            "MM_TRANSPORT_MODE": "rdma",
            "MM_CACHE_CPU_MAX_BYTES": "0",
            "MM_CACHE_GPU_MAX_BYTES": "21474836480",
            "MM_EMBEDDING_CACHE_CONFIG": (
                '{"local":{"cpu_max_bytes":0,"gpu_max_bytes":21474836480},'
                '"remote":{"enable":false}}'
            ),
            "MM_HASH_KEY_CACHE_MAX_BYTES": "2147483648",
            "MM_PREPROCESS_MAX_WORKERS": "4",
            "TMPDIR": "/tmp",
            "TEMP": "/tmp",
            "TMP": "/tmp",
            "VIT_CONCURRENCY": "256",
            "VIT_MAX_QUEUE_SIZE": "256",
            "VIT_GPU_MAX_BATCH_SIZE": "256",
            "VIT_MAX_BATCH_IMAGES": "8",
            "VIT_MAX_BATCH_PATCHES": "32768",
            "VIT_BATCH_WAIT_MS": "5",
            "VIT_MAX_CONCURRENT_REQUESTS": "32",
            "VIT_GPU_GRAPH_CACHE_MAX_ENTRIES": "0",
            "GREENNET_CONFIG": '{"enabled": false}',
        }
        old_tempdir = tempfile.tempdir
        tempfile.tempdir = "/tmp"

        def _restore_tempdir():
            tempfile.tempdir = old_tempdir

        self.addCleanup(_restore_tempdir)

        with patch.dict(os.environ, vit_env, clear=False):
            vit_py_env = server_args.setup_args([])
            vit_engine_cfg = EngineConfig.create(vit_py_env)
            vit_model_cfg = ModelFactory.create_model_config(
                model_args=vit_py_env.model_args,
                lora_config=vit_py_env.lora_config,
                kv_cache_config=vit_engine_cfg.kv_cache_config,
                profiling_debug_logging_config=vit_engine_cfg.profiling_debug_logging_config,
                generate_env_config=vit_py_env.generate_env_config,
                embedding_config=vit_py_env.embedding_config,
                quantization_config=vit_py_env.quantization_config,
                render_config=vit_py_env.render_config,
                eplb_config=vit_py_env.eplb_config,
                vit_config=vit_py_env.vit_config,
            )

        engine = MultimodalMixinFactory.create_multimodal_process_engine(
            model_config=vit_model_cfg,
            engine_config=vit_engine_cfg,
            vit_config=vit_py_env.vit_config,
            device="cuda:0",
        )
        self.addCleanup(engine.stop)

        grpc_server = grpc.server(futures.ThreadPoolExecutor(max_workers=8))
        add_MultimodalRpcServiceServicer_to_server(
            MultimodalRpcServer(engine), grpc_server
        )
        port = grpc_server.add_insecure_port("127.0.0.1:0")
        grpc_server.start()
        self.addCleanup(lambda: grpc_server.stop(0).wait())

        channel = grpc.aio.insecure_channel(
            f"127.0.0.1:{port}",
            options=[
                ("grpc.max_send_message_length", 1024 * 1024 * 1024),
                ("grpc.max_receive_message_length", 1024 * 1024 * 1024),
            ],
        )
        stub = MultimodalRpcServiceStub(channel)
        client = MasterClient()
        try:
            fe_env = {
                "MODEL_TYPE": "hy_v4_flash",
                "CHECKPOINT_PATH": ckpt,
                "TOKENIZER_PATH": ckpt,
                "VIT_SEPARATION": "2",
                "ROLE_TYPE": "FRONTEND",
                "SEQ_SIZE_PER_BLOCK": "128",
                "PREFILL_CP_SIZE": "4",
                "PREFILL_CP_KV_CACHE_SHARDED": "0",
                "SP_TYPE": "dspark",
                "SP_MODEL_TYPE": "hy_v4_flash_dfly",
                "MAX_SEQ_LEN": "131072",
            }
            with patch.dict(os.environ, fe_env, clear=False):
                fe_py_env = server_args.setup_args([])
                fe_engine_cfg = EngineConfig.create(fe_py_env, nccl_comm_config=None)
                fe_model_cfg = ModelFactory.create_model_config(
                    model_args=fe_py_env.model_args,
                    lora_config=fe_py_env.lora_config,
                    kv_cache_config=fe_engine_cfg.kv_cache_config,
                    profiling_debug_logging_config=fe_engine_cfg.profiling_debug_logging_config,
                    generate_env_config=fe_py_env.generate_env_config,
                    embedding_config=fe_py_env.embedding_config,
                    quantization_config=fe_py_env.quantization_config,
                    render_config=fe_py_env.render_config,
                    eplb_config=fe_py_env.eplb_config,
                    vit_config=fe_py_env.vit_config,
                )
            visitor = create_backend_rpc_server_visitor(fe_py_env, fe_model_cfg)
            visitor.master_client = client

            tokenizer = BaseTokenizer(ckpt)
            renderer = Hy4FlashRenderer(
                tokenizer,
                RendererParams(
                    model_type="hy_v4_flash",
                    max_seq_len=fe_model_cfg.max_seq_len,
                    eos_token_id=tokenizer.eos_token_id,
                    stop_word_ids_list=fe_model_cfg.special_tokens.stop_words_id_list,
                ),
                fe_py_env.generate_env_config,
                fe_py_env.render_config,
            )

            buf_small = io.BytesIO()
            Image.new("RGB", (64, 64), (120, 40, 200)).save(buf_small, format="JPEG")
            small_url = "data:image/jpeg;base64," + base64.b64encode(
                buf_small.getvalue()
            ).decode("ascii")

            with tempfile.NamedTemporaryFile(suffix=".jpeg", delete=False) as tmp_f:
                tmp_path = tmp_f.name
                Image.new("RGB", (2048, 1360), (40, 180, 90)).save(
                    tmp_path, format="JPEG"
                )
            self.addCleanup(lambda: os.path.exists(tmp_path) and os.unlink(tmp_path))

            vit_addr = RoleAddr(
                role=RoleType.VIT, ip="127.0.0.1", http_port=1, grpc_port=port
            )
            prefill_addr = RoleAddr(
                role=RoleType.PREFILL, ip="127.0.0.2", http_port=8000, grpc_port=8001
            )
            status = {
                "role": "VIT",
                "server_ip": vit_addr.ip,
                "http_port": vit_addr.http_port,
                "grpc_port": vit_addr.grpc_port,
            }

            for req_id, url in ((2001, small_url), (2002, tmp_path)):
                with self.subTest(url=url[:40]):
                    chat_req = ChatCompletionRequest(
                        messages=[
                            ChatMessage(
                                role=RoleEnum.user,
                                content=[
                                    ContentPart(
                                        type=ContentPartTypeEnum.image_url,
                                        image_url=ImageURL(url=url),
                                    ),
                                    ContentPart(
                                        type=ContentPartTypeEnum.text, text="Describe"
                                    ),
                                ],
                            )
                        ]
                    )
                    rendered = renderer.render_chat(chat_req)
                    req = GenerateInput(
                        req_id,
                        torch.tensor(rendered.input_ids, dtype=torch.int32),
                        rendered.multimodal_inputs,
                        GenerateConfig(),
                    )
                    keys = multimodal_cache_keys(req)
                    client.get_backend_role_addrs = AsyncMock(
                        side_effect=[
                            FlexlbResponse(
                                role_addrs=[vit_addr],
                                result={"server_status": [status]},
                            ),
                            FlexlbResponse.ok([prefill_addr, vit_addr]),
                        ]
                    )
                    t0 = time.perf_counter()
                    route_err = await visitor.get_master_route_addrs(req)
                    route_s = time.perf_counter() - t0
                    self.assertIsNone(route_err, f"route failed: {route_err}")

                    wire = MultimodalInputsPB(request_id=req_id + 100)
                    wire.multimodal_inputs.extend(
                        iter_multimodal_inputs(req, req.generate_config)
                    )
                    t1 = time.perf_counter()
                    output = await stub.RemoteMultimodalEmbedding(wire, timeout=120)
                    emb_s = time.perf_counter() - t1
                    emb = trans_tensor(output.multimodal_embedding)
                    print(
                        f"[HY4_REPRO] req_id={req_id} route_s={route_s:.3f} emb_s={emb_s:.3f} "
                        f"emb_shape={tuple(emb.shape)} keys={keys}",
                        flush=True,
                    )
                    self.assertGreater(emb.shape[0], 0)
        finally:
            await client.close()
            await channel.close()


if __name__ == "__main__":
    unittest.main()
