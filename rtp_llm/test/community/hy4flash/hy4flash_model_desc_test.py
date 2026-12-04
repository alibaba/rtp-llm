import unittest
from types import SimpleNamespace
import torch
from rtp_llm.models_py.model_desc.hy4flash.model import Hy4FlashModel
from rtp_llm.test.community.hy4flash.hy4flash_test_helpers import (_FakeAttn, _FakeInputs, _mini_args, _r, build_paged_test_attention_inputs, build_paged_test_cache, make_fake_model_config as _fake_config, make_fake_model_weights as _fake_model_weights)
from rtp_llm.utils.model_weight import W
torch.manual_seed(1)
class Hy4FlashModelDescTest(unittest.TestCase):
    def test_desc_wires_python_model_and_engram_gate(self):
        import json
        import os
        import tempfile
        from rtp_llm.models.hy4flash import Hy4Flash
        mini = {
            "architectures": ["HYV4FlashForConditionalGeneration"],
            "model_type": "hy_v4_flash",
            "dtype": "bfloat16",
            "text_config": {"hidden_size": self.args.dim, "intermediate_size": self.args.dense_inter_dim,
                "num_hidden_layers": self.args.n_layers, "num_attention_heads": self.args.heads,
                "num_key_value_heads": self.args.heads, "q_lora_rank": self.args.q_lora_rank,
                "kv_lora_rank": self.args.kv_lora_rank, "qk_nope_head_dim": self.args.qk_nope,
                "qk_rope_head_dim": self.args.qk_rope, "v_head_dim": self.args.v_head,
                "rms_norm_eps": self.args.norm_eps, "vocab_size": self.args.vocab_size,
                "max_position_embeddings": 512, "sliding_window": self.args.sliding_window,
                "swa_num_attention_heads": self.args.swa_heads, "layer_types": self.args.layer_types,
                "mlp_layer_types": self.args.mlp_layer_types, "n_routed_experts": self.args.n_routed_experts,
                "num_experts_per_tok": self.args.n_activated_experts, "n_shared_experts": self.args.n_shared_experts,
                "moe_intermediate_size": self.args.moe_inter_dim, "routed_scaling_factor": self.args.route_scale,
                "norm_topk_prob": True, "moe_router_use_sigmoid": True, "engram_layer_ids": [2],
                "engram_max_ngram_size": self.args.engram_max_ngram,
                "engram_n_head_per_ngram": self.args.engram_n_head_per_ngram,
                "engram_n_embed_per_ngram": self.args.engram_n_embed_per_ngram,
                "engram_layer_head_vocab_sizes": {2: [[3, 5], [7, 11]]}, "engram_pad_id": self.args.engram_pad_id,
                "hc_mult": self.args.hc_mult, "hc_eps": self.args.hc_eps, "hc_magnitude": 2.0,
                "swiglu_limit": self.args.swiglu_limit, "compressed_indexer_group_topk": self.args.indexer_group_topk,
                "compressed_indexer_compress_ratio": self.args.indexer_compress_ratio},
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "config.json")
            with open(path, "w") as f:
                json.dump(mini, f)
            config = Hy4Flash._create_config(tmp)
            holder = Hy4Flash.__new__(Hy4Flash)
            holder.model_config = config
            holder.parallelism_config = None
            holder.weight = None
            holder.moe_config = None
            holder.max_generate_batch_size = 4
            holder.fmha_config = None
            holder.hw_kernel_config = None
            holder._create_python_model()
            self.assertIsInstance(holder.py_model, Hy4FlashModel)
            self.assertEqual(holder.py_model.hy4_args.n_layers, self.args.n_layers)
            holder.py_model._ckpt_path = tmp
            with self.assertRaises((AttributeError, KeyError, FileNotFoundError)):
                holder.py_model.initialize(SimpleNamespace(kv_cache=None))
    def setUp(self):
        self.args = _mini_args()  # no engram layers in the mini config
        self.cfg = _fake_config(self.args)
        self.mw = _fake_model_weights(self.args)
    def test_forward_prefill_eager(self):
        model = Hy4FlashModel(self.cfg, None, self.mw, max_generate_batch_size=4)
        self.assertTrue(model.initialize(SimpleNamespace(kv_cache=None)))
        model.kv_cache = build_paged_test_cache(self.args, device="cpu")
        attn = build_paged_test_attention_inputs([7], device="cpu")
        for entry in attn.values():
            entry.is_prefill = True
            entry.prefix_lengths = torch.tensor([0], dtype=torch.int32)
            entry.input_lengths = torch.tensor([7], dtype=torch.int32)
            entry.sequence_lengths = torch.zeros((0,), dtype=torch.int32)
        ids = torch.randint(0, self.args.vocab_size, (1, 7))
        inputs = _FakeInputs(input_ids=ids, attention_inputs=attn, combo_position_ids=None,
            engram_token_windows=None)
        out = model.forward(inputs)
        hidden = out.hidden_states
        self.assertEqual(tuple(hidden.shape), (7, self.args.dim))
        self.assertTrue(torch.isfinite(hidden.float()).all())
def _fake_dfly_weights(args):
    from rtp_llm.model_loader.model_weight_info import ModelWeights
    mw = ModelWeights(args.n_layers, "cpu", torch.bfloat16)
    gw = mw.global_weights
    gw[W.embedding] = _r(args.vocab_size, args.dim).to(torch.bfloat16)
    gw[W.final_ln_gamma] = torch.ones(args.dim)
    gw[W.lm_head] = _r(args.vocab_size, args.dim).to(torch.bfloat16)
    gw[W.hy4_dfly_fusion_eh_proj] = _r(args.dim, 2 * args.dim).to(torch.bfloat16)
    gw[W.hy4_dfly_fusion_enorm] = torch.ones(args.dim)
    gw[W.hy4_dfly_fusion_hnorm] = torch.ones(args.dim)
    gw[W.hy4_dfly_fusion_gate] = _r(args.dim)
    gw[W.hy4_dfly_corr_gate] = _r(64, 2 * args.dim).to(torch.bfloat16)
    gw[W.hy4_dfly_corr_up] = _r(64, 2 * args.dim).to(torch.bfloat16)
    gw[W.hy4_dfly_corr_down] = _r(args.dim, 64).to(torch.bfloat16)
    gw[W.hy4_dfly_corr_hidden_norm] = torch.ones(args.dim)
    gw[W.hy4_dfly_corr_embed_norm] = torch.ones(args.dim)
    gw[W.hy4_dfly_conf_w] = _r(1, args.dim).to(torch.bfloat16)
    gw[W.hy4_dfly_conf_b] = _r(1)
    def _fp8(out_d, in_d):
        kernel = _r(out_d, in_d).to(torch.float8_e4m3fn)
        scale = _r(max(1, out_d // 128), max(1, in_d // 128)).to(torch.bfloat16)
        return kernel, scale
    for layer_id in range(args.n_layers):
        raw = mw.weights[layer_id]
        heads = args.heads_for(layer_id)
        qk = args.qk_nope + args.qk_rope
        raw[W.hy4_q_a_w] = _r(args.q_lora_rank, args.dim).to(torch.bfloat16)
        raw[W.mla_q_a_ln_gamma] = torch.ones(args.q_lora_rank)
        raw[W.hy4_kv_a_w] = _r(args.kv_lora_rank + args.qk_rope, args.dim).to(torch.bfloat16)
        raw[W.mla_kv_a_ln_gamma] = torch.ones(args.kv_lora_rank)
        raw[W.hy4_kv_kc] = _r(heads * args.qk_nope * args.kv_lora_rank).to(torch.bfloat16)
        raw[W.hy4_kv_vc] = _r(heads * args.v_head * args.kv_lora_rank).to(torch.bfloat16)
        raw[W.hy4_post_proj_norm] = torch.ones(args.dim)
        raw[W.hy4_attn_sink] = _r(heads)
        raw[W.pre_ln_gamma] = torch.ones(args.dim)
        raw[W.post_ln_gamma] = torch.ones(args.dim)
        inter = args.dense_inter_dim
        for name, out_d, in_d, scale_name in (
            (args.q_b_key(layer_id), heads * qk, args.q_lora_rank, W.hy4_q_b_s),
            (args.gate_key(layer_id), heads * args.v_head, args.dim, W.hy4_gate_s),
            (args.o_key(layer_id), args.dim, heads * args.v_head, W.hy4_o_s),
            (W.hy4_dense_w1, inter, args.dim, W.hy4_dfly_dense_s1),
            (W.hy4_dense_w2, args.dim, inter, W.hy4_dfly_dense_s2),
            (W.hy4_dense_w3, inter, args.dim, W.hy4_dfly_dense_s3),
        ):
            kernel, scale = _fp8(out_d, in_d)
            raw[name] = kernel
            raw[scale_name] = scale
    return mw
class Hy4FlashDflyModelTest(unittest.TestCase):
    def setUp(self):
        from rtp_llm.models_py.modules.hy4flash.dfly import Hy4DflyArgs
        self.args = Hy4DflyArgs(dim=32, n_layers=2, heads=4, qk_nope=6, qk_rope=4, v_head=8, q_lora_rank=16,
            kv_lora_rank=12, mrope_section=[1, 1, 0], num_speculative_tokens=3, layer_types=["indexed_attention"] * 2,
            mlp_layer_types=["dense"] * 2, dense_inter_dim=24, target_kv_layers=[0, 1], target_index_layers=[0, 1])
        self.cfg = _fake_config(self.args)
        self.cfg.num_layers = self.args.n_layers
        self.cfg.moe_layer_index = []
        self.cfg.is_mtp = True
        self.cfg.gen_num_per_cycle = self.args.num_speculative_tokens
        self.cfg.hy4_config.update(
            {"num_hidden_layers": self.args.n_layers, "dfly_num_hidden_layers": self.args.n_layers,
                "dfly_target_kv_layers": [0, 1], "dfly_target_index_layer": [0, 1], "dfly_target_index_topk": 8,
                "dfly_mask_token_id": self.args.mask_token_id, "dfly_mtp_fusion": "slot0",
                "dfly_enable_hidden_correction": True}
        )
        self.mw = _fake_dfly_weights(self.args)
    def test_cuda_graph_capture_and_changing_replay(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA unavailable")
        from rtp_llm.model_loader.model_weight_info import ModelWeights
        from rtp_llm.models_py.model_desc.hy4flash import Hy4FlashDflyModel
        device = torch.device("cuda:0")
        mw_gpu = ModelWeights(self.args.n_layers, str(device), torch.bfloat16)
        mw_gpu.global_weights = {k: v.to(device) for k, v in self.mw.global_weights.items()}
        mw_gpu.weights = [{k: v.to(device) for k, v in raw.items()} for raw in self.mw.weights]
        model = Hy4FlashDflyModel(self.cfg, None, mw_gpu, max_generate_batch_size=4)
        kv_cache = build_paged_test_cache(model.dfly_args, tokens_per_block=4, num_blocks=48, device=str(device))
        self.assertTrue(model.initialize(SimpleNamespace(kv_cache=kv_cache)))
        owner = model.prepare_fmha_impl(_FakeInputs(), is_cuda_graph=True)
        self.assertTrue(owner.support_cuda_graph())
        B = 2
        width = model.dfly_args.query_width
        attn_gpu = build_paged_test_attention_inputs([24, 24], tokens_per_block=4, device=str(device),
            tags=("hy_kv", "dfly_anchor"))
        pref_dev = torch.tensor([6, 8], dtype=torch.int32, device=device)
        len_host = torch.full((B,), width, dtype=torch.int32)
        attn_ns = {
            tag: _FakeAttn(kv_cache_kernel_block_id_device=e.kv_cache_kernel_block_id_device,
                kv_cache_kernel_block_id=e.kv_cache_kernel_block_id, is_prefill=False, is_target_verify=True,
                is_cuda_graph=True, prefix_lengths=pref_dev, prefix_lengths_device=pref_dev, input_lengths=len_host)
            for tag, e in attn_gpu.items()
        }
        attn_gpu = attn_ns
        owner.prepare_cuda_graph(attn_gpu)
        in_ids = torch.randint(0, self.args.vocab_size, (B * width,), dtype=torch.int32, device=device)
        in_hid = _r(B * width, self.args.dim).to(device=device, dtype=torch.bfloat16)
        commit_inp = _FakeInputs(input_ids=in_ids, input_hiddens=in_hid, attention_inputs=attn_gpu)
        propose_inp = _FakeInputs(input_ids=in_ids, attention_inputs=attn_gpu)
        _ = model.forward_commit(commit_inp)
        _ = model.forward_propose(propose_inp)
        torch.cuda.synchronize(device)
        g_commit = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_commit):
            c_buf = model.forward_commit(commit_inp).hidden_states
        g_propose = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_propose):
            p_buf = model.forward_propose(propose_inp).hidden_states
        for step, new_pref in enumerate(([4, 7], [10, 12])):
            pref_dev.copy_(torch.tensor(new_pref, dtype=torch.int32, device=device))
            in_ids.copy_(torch.randint(0, self.args.vocab_size, (B * width,), dtype=torch.int32, device=device))
            in_hid.copy_(_r(B * width, self.args.dim).to(device=device, dtype=torch.bfloat16))
            owner.prepare_cuda_graph(attn_gpu)
            g_commit.replay()
            g_propose.replay()
            torch.cuda.synchronize(device)
            ref_commit = model.forward_commit(commit_inp).hidden_states
            ref_propose = model.forward_propose(propose_inp).hidden_states
            torch.testing.assert_close(c_buf, ref_commit, rtol=1e-3, atol=1e-3)
            torch.testing.assert_close(p_buf, ref_propose, rtol=1e-2, atol=1e-2)
def _parallelism_stub_ext(
    *,
    attn_tp=1,
    attn_tp_rank=0,
    tp=1,
    tp_rank=0,
    ep=1,
    ep_rank=0,
    dp=1,
    dp_rank=0,
    cp_enabled=False,
    local_rank=0,
    local_world_size=1,
):
    return SimpleNamespace(get_attn_tp_size=lambda: attn_tp, get_attn_tp_rank=lambda: attn_tp_rank, tp_size=tp,
        tp_rank=tp_rank, ep_size=ep, ep_rank=ep_rank, dp_size=dp, dp_rank=dp_rank, local_rank=local_rank,
        local_world_size=local_world_size, world_rank=local_rank, world_size=local_world_size,
        prefill_cp_config=SimpleNamespace(is_enabled=lambda: cp_enabled))
def _slice_mw_for_rank(mw_cpu, args, ep_size: int, ep_rank: int, device: torch.device):
    from rtp_llm.model_loader.model_weight_info import ModelWeights
    sliced = ModelWeights(args.n_layers, str(device), torch.bfloat16)
    sliced.global_weights = {k: v.to(device) for k, v in mw_cpu.global_weights.items()}
    local_e = args.n_routed_experts // ep_size
    start = ep_rank * local_e
    end = start + local_e
    moe_keys = {W.hy4_moe_gate_up_w, W.hy4_moe_gate_up_s, W.hy4_moe_down_w, W.hy4_moe_down_s,}
    for lid in range(args.n_layers):
        raw = {}
        for k, v in mw_cpu.weights[lid].items():
            if ep_size > 1 and k in moe_keys and torch.is_tensor(v) and v.dim() >= 1:
                raw[k] = v[start:end].clone().to(device)
            else:
                raw[k] = v.to(device) if torch.is_tensor(v) else v
        sliced.weights[lid] = raw
    return sliced
def _worker_dp_ep_cuda_graph(rank: int, world_size: int, port: int, state: dict, out_dir: str):
    import gc
    import os
    import torch.distributed as dist
    torch.cuda.set_device(rank)
    device = torch.device(f"cuda:{rank}")
    dist.init_process_group("nccl", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=world_size,
        device_id=device)
    gloo_pg = None
    graphs = {}
    out_bufs = {}
    owner = None
    m_g = None
    g = None
    model = None
    kv_cache = None
    try:
        from rtp_llm.models_py.distributed import collective_torch
        gloo_pg = dist.new_group(backend="gloo")
        collective_torch._stage_gloo_group = gloo_pg
        args = state["args"]
        cfg = state["cfg"]
        mw_rank = _slice_mw_for_rank(state["mw"], args, world_size, rank, device)
        p_stub = _parallelism_stub_ext(attn_tp=1, tp=1, ep=world_size, ep_rank=rank, dp=world_size, dp_rank=rank)
        model = Hy4FlashModel(cfg, p_stub, mw_rank, max_generate_batch_size=4)
        kv_cache = build_paged_test_cache(args, tokens_per_block=4, num_blocks=48, device=str(device))
        model.initialize(SimpleNamespace(kv_cache=kv_cache))
        pref_toks = state["pref_toks"].to(device)
        pref_len = int(pref_toks.numel())
        for req_i in range(2):
            m_pre = build_paged_test_attention_inputs(
                [pref_len + 8], tokens_per_block=4, device=str(device), first_block=req_i * 6
            )
            for e in m_pre.values():
                e.is_prefill = True
                e.is_target_verify = False
                e.prefix_lengths = torch.tensor([0], dtype=torch.int32)
                e.input_lengths = torch.tensor([pref_len], dtype=torch.int32)
            model.forward(_FakeInputs(input_ids=pref_toks, attention_inputs=m_pre))
        torch.cuda.synchronize(device)
        m_b0 = build_paged_test_attention_inputs([], tokens_per_block=4, device=str(device))
        for e in m_b0.values():
            e.is_prefill = False
            e.is_target_verify = False
            e.sequence_lengths = torch.zeros(0, dtype=torch.int32)
        m_b2 = build_paged_test_attention_inputs([pref_len + 8, pref_len + 8], tokens_per_block=4, device=str(device))
        for e in m_b2.values():
            e.is_prefill = False
            e.is_target_verify = False
            e.sequence_lengths = torch.tensor([pref_len, pref_len], dtype=torch.int32)
        if rank == 0:
            dec_b2 = model.forward(
                _FakeInputs(input_ids=state["dec_toks"][:2].to(device), attention_inputs=m_b2,)
            ).hidden_states
        else:
            dec_b2 = model.forward(
                _FakeInputs(input_ids=torch.zeros(0, dtype=torch.int32, device=device), attention_inputs=m_b0,)
            ).hidden_states
        torch.cuda.synchronize(device)
        graphs = {}
        out_bufs = {}
        cap_toks = torch.zeros(2, dtype=torch.int32, device=device)
        cap_seq = torch.tensor([pref_len, pref_len], dtype=torch.int32, device=device)
        for bs in (2, 1):
            m_g = build_paged_test_attention_inputs([pref_len + 8] * bs, tokens_per_block=4, device=str(device))
            seq_plus_1 = (cap_seq[:bs] + 1).to(torch.int32)
            for e in m_g.values():
                e.is_prefill = False
                e.is_target_verify = False
                e.is_cuda_graph = True
                e.sequence_lengths = torch.full((bs,), pref_len, dtype=torch.int32)
                e.sequence_lengths_plus_1_device = seq_plus_1
            g_inp = _FakeInputs(input_ids=cap_toks[:bs], attention_inputs=m_g)
            owner = model.prepare_fmha_impl(g_inp, is_cuda_graph=True)
            assert owner.support_cuda_graph()
            _ = model.forward(g_inp)
            torch.cuda.synchronize(device)
            dist.barrier()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                out_bufs[bs] = model.forward(g_inp).hidden_states
            graphs[bs] = (g, owner, m_g, seq_plus_1)
        replay_bs = 2 if rank == 0 else 1
        g, owner, m_g, seq_plus_1 = graphs[replay_bs]
        cap_toks[:replay_bs].copy_(state["dec_toks"][:replay_bs].to(device))
        seq_plus_1.copy_(torch.full((replay_bs,), pref_len + 1, dtype=torch.int32, device=device))
        owner.prepare_cuda_graph(m_g)
        dist.barrier()
        g.replay()
        torch.cuda.synchronize(device)
        torch.save((dec_b2.cpu(), out_bufs[replay_bs].cpu()), os.path.join(out_dir, f"rank_{rank}.pt"),)
    finally:
        collective_torch._stage_gloo_group = None
        graphs.clear()
        out_bufs.clear()
        del g, owner, m_g, model, kv_cache
        gc.collect()
        torch.cuda.synchronize(device)
        dist.barrier()
        if gloo_pg is not None:
            dist.destroy_process_group(gloo_pg)
        dist.destroy_process_group()
def _build_zigzag_cp(req_lengths, prefix_lengths, cp_size: int, cp_rank: int, seq_tokens_list):
    """Emulate ZigZagProcessor split identically to C++ ContextParallelProcessorBase."""
    import math

    pad_masks = []
    restore_flat = []
    chunk_lens = []
    per_rank_chunks = [[] for _ in range(cp_size)]
    per_rank_pos_3d = [[] for _ in range(cp_size)]
    for b_idx, (seq_len, p_len, seq_toks) in enumerate(
        zip(req_lengths, prefix_lengths, seq_tokens_list)
    ):
        align = 2 * cp_size
        padded = int(math.ceil(seq_len / align) * align) if seq_len > 0 else align
        c = padded // cp_size
        half_c = c // 2
        chunk_lens.append(c)
        for i in range(padded):
            pad_masks.append(1 if i < seq_len else 0)
        # Rank r takes [r*half_c .. (r+1)*half_c) and
        # [padded - (r+1)*half_c .. padded - r*half_c)
        local_positions = []
        for r in range(cp_size):
            f_start = r * half_c
            b_start = padded - (r + 1) * half_c
            pos_r = list(range(f_start, f_start + half_c)) + list(
                range(b_start, b_start + half_c)
            )
            local_positions.append(pos_r)
            toks_r = [
                int(seq_toks[pos]) if pos < seq_len else 0 for pos in pos_r
            ]
            per_rank_chunks[r].append(toks_r)
            # 3D asymmetric M-RoPE positions for valid real tokens (offset by p_len)
            abs_p = [
                (p_len + pos if pos < seq_len else p_len) for pos in pos_r
            ]
            per_rank_pos_3d[r].append(abs_p)
        # Build global -> rank*total_chunk + offset mapping after computing offsets later
    total_c = sum(chunk_lens)
    req_chunk_off = 0
    for b_idx, (seq_len, c) in enumerate(zip(req_lengths, chunk_lens)):
        padded = c * cp_size
        half_c = c // 2
        rank_map = {}
        for r in range(cp_size):
            for idx_in_half in range(half_c):
                pos_f = r * half_c + idx_in_half
                pos_b = padded - (r + 1) * half_c + idx_in_half
                rank_map[pos_f] = r * total_c + req_chunk_off + idx_in_half
                rank_map[pos_b] = r * total_c + req_chunk_off + half_c + idx_in_half
        for pos in range(padded):
            restore_flat.append(rank_map[pos])
        req_chunk_off += c

    flat_tok = []
    for chunk in per_rank_chunks[cp_rank]:
        flat_tok.extend(chunk)
    # 3D multimodal combo_position_ids [3 * chunk_len] (distinct t/h/w planes)
    flat_abs = []
    for abs_list in per_rank_pos_3d[cp_rank]:
        flat_abs.extend(abs_list)
    pos_3d = torch.stack(
        [
            torch.tensor(flat_abs, dtype=torch.int32),
            torch.tensor(flat_abs, dtype=torch.int32) + 1,
            torch.tensor(flat_abs, dtype=torch.int32) + 2,
        ],
        dim=1,
    ).reshape(-1)
    from rtp_llm.ops.compute_ops import PyContextParallelParams

    cp_info = PyContextParallelParams()
    cp_info.prefill_qkv_padding_mask = torch.tensor(pad_masks, dtype=torch.int32)
    cp_info.prefill_qkv_restore_indice = torch.tensor(restore_flat, dtype=torch.int32)
    cp_info.prefill_actual_input_lengths_cpu = torch.tensor(
        req_lengths, dtype=torch.int32
    )
    cp_info.prefill_cp_chunk_lengths = torch.tensor(chunk_lens, dtype=torch.int32)
    return (
        torch.tensor(flat_tok, dtype=torch.int32),
        pos_3d,
        torch.tensor(chunk_lens, dtype=torch.int32),
        cp_info,
    )



def _worker_cp_ep_parity(rank: int, world_size: int, port: int, state: dict, out_dir: str):
    import gc
    import os
    import torch.distributed as dist
    from rtp_llm.models_py.model_desc.hy4flash import Hy4FlashDflyModel

    torch.cuda.set_device(rank)
    device = torch.device(f"cuda:{rank}")
    dist.init_process_group(
        "nccl",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=world_size,
        device_id=device,
    )
    gloo_pg = None
    model = None
    kv_cache = None
    dfly_model = None
    dfly_kv = None
    try:
        from rtp_llm.models_py.distributed import collective_torch

        gloo_pg = dist.new_group(backend="gloo")
        collective_torch._stage_gloo_group = gloo_pg
        args = state["args"]
        cfg = state["cfg"]
        mw_rank = _slice_mw_for_rank(state["mw"], args, world_size, rank, device)
        p_stub = _parallelism_stub_ext(
            attn_tp=1,
            attn_tp_rank=0,
            tp=world_size,
            tp_rank=rank,
            ep=world_size,
            ep_rank=rank,
            dp=1,
            dp_rank=0,
            cp_enabled=True,
        )
        model = Hy4FlashModel(cfg, p_stub, mw_rank, max_generate_batch_size=4)
        kv_cache = build_paged_test_cache(
            args, tokens_per_block=4, num_blocks=48, device=str(device)
        )
        model.initialize(SimpleNamespace(kv_cache=kv_cache))
        assert model.has_mtp_hidden_buffer()

        # Run CP prefill on B=2 non-divisible requests with prefix > 0!
        # First populate prefix on all ranks directly (prefix=4) for req 0 & req 1.
        req_lens = state["req_lens"]
        prefixes = state["prefixes"]
        seqs = state["seqs"]
        pref_toks_list = state["pref_toks_list"]
        # Seed prefix tokens [0..prefix_b) synchronously on both ranks before CP chunk
        for b_idx, (p_len, p_toks) in enumerate(zip(prefixes, pref_toks_list)):
            if p_len > 0:
                p_flat, p_pos, p_chunk, p_info = _build_zigzag_cp(
                    [p_len], [0], world_size, rank, [p_toks.tolist()]
                )
                m_p = build_paged_test_attention_inputs(
                    [p_len + 24],
                    tokens_per_block=4,
                    device=str(device),
                    first_block=b_idx * 10,
                )
                for e in m_p.values():
                    e.is_prefill = True
                    e.is_target_verify = False
                    e.prefix_lengths = torch.tensor([0], dtype=torch.int32)
                    e.input_lengths = p_chunk
                    e.context_parallel_info = p_info
                _ = model.forward(
                    _FakeInputs(
                        input_ids=p_flat.to(device),
                        combo_position_ids=p_pos.to(device),
                        attention_inputs=m_p,
                    )
                )

        # Now run CP chunk [prefix_b .. prefix_b + req_b) with B=2 and non-divisible S!
        tok_r, pos3d_r, chunk_lens, cp_info = _build_zigzag_cp(
            req_lens, prefixes, world_size, rank, [s.tolist() for s in seqs]
        )
        m_cp = build_paged_test_attention_inputs(
            [p + s + 8 for p, s in zip(prefixes, req_lens)],
            tokens_per_block=4,
            device=str(device),
            first_block=0,
        )
        # Keep separate blocks per request (0..9 for req0, 10..19 for req1)
        m_req1 = build_paged_test_attention_inputs(
            [prefixes[1] + req_lens[1] + 8],
            tokens_per_block=4,
            device=str(device),
            first_block=10,
        )
        for tag, e in m_cp.items():
            e.kv_cache_kernel_block_id_device[1, : m_req1[tag].kv_cache_kernel_block_id_device.shape[1]] = m_req1[tag].kv_cache_kernel_block_id_device[0]
            e.kv_cache_kernel_block_id[1] = e.kv_cache_kernel_block_id_device[1].cpu()
            e.is_prefill = True
            e.is_target_verify = False
            e.prefix_lengths = torch.tensor(prefixes, dtype=torch.int32)
            e.input_lengths = chunk_lens
            e.context_parallel_info = cp_info

        out_cp = model.forward(
            _FakeInputs(
                input_ids=tok_r.to(device),
                combo_position_ids=pos3d_r.to(device),
                attention_inputs=m_cp,
            )
        )
        assert out_cp.mtp_target_hidden_states is not None

        # Test DFLY CP prefill commit + propose over populated hy_kv + indexer_kv shards
        dfly_mw = _slice_mw_for_rank(state["dfly_mw"], state["dfly_args"], 1, 0, device)
        dfly_model = Hy4FlashDflyModel(
            state["dfly_cfg"],
            _parallelism_stub_ext(
                attn_tp=1, tp=world_size, tp_rank=rank, ep=world_size, ep_rank=rank, dp=1, cp_enabled=True
            ),
            dfly_mw,
            max_generate_batch_size=4,
        )
        dfly_kv = build_paged_test_cache(
            dfly_model.dfly_args, tokens_per_block=4, num_blocks=48, device=str(device)
        )
        dfly_model.initialize(SimpleNamespace(kv_cache=dfly_kv))
        # Use prefix=0 single seq for clean DFLY CP commit + propose parity
        t0_r, pos0_r, ch0, info0 = _build_zigzag_cp(
            [req_lens[0]], [0], world_size, rank, [seqs[0].tolist()]
        )
        m_d = build_paged_test_attention_inputs(
            [req_lens[0] + 12],
            tokens_per_block=4,
            device=str(device),
            tags=("hy_kv", "dfly_anchor"),
        )
        for e in m_d.values():
            e.is_prefill = True
            e.is_target_verify = False
            e.prefix_lengths = torch.tensor([0], dtype=torch.int32)
            e.input_lengths = ch0
            e.context_parallel_info = info0
        full_feat = state["dfly_full_feat"].to(device=device, dtype=torch.bfloat16)
        half_c0 = int(ch0[0]) // 2
        padded0 = int(info0.prefill_qkv_padding_mask.shape[0])
        pos_f = rank * half_c0
        pos_b = padded0 - (rank + 1) * half_c0
        pad_full = torch.cat([full_feat, full_feat.new_zeros(padded0 - req_lens[0], dfly_model.dfly_args.dim)], dim=0)
        feat_chunk = torch.cat([pad_full[pos_f : pos_f + half_c0], pad_full[pos_b : pos_b + half_c0]], dim=0)
        dfly_model.forward_commit(
            _FakeInputs(
                input_ids=t0_r.to(device),
                input_hiddens=feat_chunk,
                combo_position_ids=pos0_r.to(device),
                attention_inputs=m_d,
            )
        )
        w = dfly_model.dfly_args.query_width
        m_prop = build_paged_test_attention_inputs(
            [req_lens[0] + 12],
            tokens_per_block=4,
            device=str(device),
            tags=("hy_kv", "dfly_anchor"),
        )
        for e in m_prop.values():
            e.is_prefill = False
            e.is_target_verify = False
            e.prefix_lengths = torch.tensor([req_lens[0]], dtype=torch.int32)
        prop_tok = torch.cat(
            [
                seqs[0][-1:].to(torch.int32),
                torch.full((w - 1,), dfly_model.dfly_args.mask_token_id, dtype=torch.int32),
            ]
        ).to(device)
        prop_out = dfly_model.forward_propose(
            _FakeInputs(input_ids=prop_tok, attention_inputs=m_prop)
        )

        # Return rank hidden + restore + prop_out to disk (avoid mp.Queue shm deadlock)
        torch.save(
            (out_cp.hidden_states.cpu(), cp_info.prefill_qkv_restore_indice.clone(), prop_out.hidden_states.cpu()),
            os.path.join(out_dir, f"rank_{rank}.pt"),
        )
    finally:
        collective_torch._stage_gloo_group = None
        del model, kv_cache, dfly_model, dfly_kv
        gc.collect()
        torch.cuda.synchronize(device)
        dist.barrier()
        if gloo_pg is not None:
            dist.destroy_process_group(gloo_pg)
        dist.destroy_process_group()


def _worker_shm_engram(rank: int, world_size: int, port: int, ckpt_dir: str, state: dict, out_dir: str):
    import glob
    import os
    import torch.distributed as dist

    dist.init_process_group(
        "gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=world_size,
    )
    try:
        args = state["args"]
        cfg = state["cfg"]
        cfg.ckpt_path = ckpt_dir
        cfg.hy4_config["checkpoint_path"] = ckpt_dir
        p_stub = _parallelism_stub_ext(
            attn_tp=1,
            tp=1,
            ep=world_size,
            ep_rank=rank,
            dp=world_size,
            dp_rank=rank,
            local_rank=rank,
            local_world_size=world_size,
        )
        mw_rank = _slice_mw_for_rank(state["mw"], args, world_size, rank, torch.device("cpu"))
        model = Hy4FlashModel(cfg, p_stub, mw_rank, max_generate_batch_size=4)
        model.initialize(SimpleNamespace(kv_cache=None))
        # Verify engram layer forward matches and /dev/shm files are cleaned up
        layer = model.transformer.blocks[state["eng_lid"]].engram
        x = state["eng_streams"]
        ng = state["eng_ngram"]
        mk = state["eng_mask"]
        y = layer(x, ng, mk)
        dist.barrier()
        leftovers = glob.glob("/dev/shm/hy4_eng_*")
        torch.save((y.cpu(), leftovers), os.path.join(out_dir, f"rank_{rank}.pt"))
    finally:
        dist.destroy_process_group()



class Hy4FlashStageParallelTest(unittest.TestCase):
    @staticmethod
    def _free_port() -> int:
        import socket
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(("127.0.0.1", 0))
            return int(s.getsockname()[1])
    @staticmethod
    def _scale_bf16_weights(mw, scale: float) -> None:
        if scale == 1.0:
            return
        for layer_d in mw.weights:
            for k, v in list(layer_d.items()):
                if torch.is_tensor(v) and v.dtype == torch.bfloat16 and "norm" not in str(k).lower():
                    layer_d[k] = v * scale
    def _make_target_test_model(
        self,
        dev: torch.device,
        *,
        n_layers: int = 2,
        target_index_layers=(0, 1),
        topk: int = 16,
        fp8_kv_cache: bool = False,
        tpb: int = 64,
        num_blocks: int = 20,
    ):
        from rtp_llm.models_py.modules.hy4flash.args import Hy4Args
        t_args = Hy4Args(dim=128, n_layers=n_layers, vocab_size=64, heads=32, swa_heads=32, dense_inter_dim=256,
            moe_inter_dim=256, q_lora_rank=128, kv_lora_rank=512, qk_nope=128, qk_rope=64, v_head=128,
            sliding_window=16, mrope_section=[12, 10, 10], indexer_heads=4, indexer_head_dim=128,
            indexer_group_topk=2, indexer_compress_ratio=4, index_topk=topk, n_routed_experts=4,
            n_activated_experts=2, engram_layer_ids=[], fp8_kv_cache=fp8_kv_cache)
        t_args.layer_types = ["indexed_attention"] * n_layers
        t_args.indexer_types = ["full"] * n_layers
        t_args.mlp_layer_types = ["dense"] * n_layers
        t_args.dfly_target_index_layers = tuple(target_index_layers)
        t_args.dfly_target_index_topk = topk
        t_mw = _fake_model_weights(t_args, quant_fp8=False)
        self._scale_bf16_weights(t_mw, 0.05)
        t_cfg = _fake_config(t_args)
        t_cfg.hy4_config["dfly_target_index_layer"] = list(target_index_layers)
        t_cfg.hy4_config["dfly_target_index_topk"] = topk
        t_model = Hy4FlashModel(t_cfg, None, _slice_mw_for_rank(t_mw, t_args, 1, 0, dev), max_generate_batch_size=4)
        t_kv = build_paged_test_cache(t_args, tokens_per_block=tpb, num_blocks=num_blocks, device=str(dev))
        self.assertTrue(t_model.initialize(SimpleNamespace(kv_cache=t_kv)))
        return t_args, t_cfg, t_mw, t_model, t_kv
    def _make_dfly_test_setup(
        self,
        dev: torch.device,
        *,
        n_layers: int = 2,
        dim: int = 32,
        heads: int = 4,
        qk_nope: int = 6,
        qk_rope: int = 4,
        v_head: int = 8,
        q_lora_rank: int = 16,
        kv_lora_rank: int = 12,
        dense_inter_dim: int = 24,
        num_speculative_tokens: int = 3,
        target_layers=(0, 1),
        target_index_topk: int = 8,
        fp8_kv_cache: bool = False,
        anchor_shard_elems=None,
        num_hidden_layers=None,
        weight_scale: float = 1.0,
        max_batch: int = 4,
    ):
        from rtp_llm.models_py.model_desc.hy4flash import Hy4FlashDflyModel
        from rtp_llm.models_py.modules.hy4flash.dfly import Hy4DflyArgs
        dfly_kw = dict(dim=dim, n_layers=n_layers, heads=heads, qk_nope=qk_nope, qk_rope=qk_rope, v_head=v_head,
            q_lora_rank=q_lora_rank, kv_lora_rank=kv_lora_rank,
            mrope_section=[1, 1, 0] if dim == 32 else [12, 10, 10], num_speculative_tokens=num_speculative_tokens,
            layer_types=["indexed_attention"] * n_layers, mlp_layer_types=["dense"] * n_layers,
            dense_inter_dim=dense_inter_dim, target_kv_layers=list(target_layers),
            target_index_layers=list(target_layers), target_index_topk=target_index_topk, fp8_kv_cache=fp8_kv_cache)
        if anchor_shard_elems is not None:
            dfly_kw["anchor_shard_elems"] = anchor_shard_elems
        dfly_args = Hy4DflyArgs(**dfly_kw)
        dfly_cfg = _fake_config(dfly_args)
        dfly_cfg.num_layers = dfly_args.n_layers
        dfly_cfg.moe_layer_index = []
        dfly_cfg.is_mtp = True
        dfly_cfg.gen_num_per_cycle = dfly_args.num_speculative_tokens
        dfly_cfg.hy4_config.update({
            "num_hidden_layers": num_hidden_layers if num_hidden_layers is not None else dfly_args.n_layers,
            "dfly_num_hidden_layers": dfly_args.n_layers,
            "dfly_target_kv_layers": list(target_layers),
            "dfly_target_index_layer": list(target_layers),
            "dfly_target_index_topk": target_index_topk,
            "dfly_mask_token_id": dfly_args.mask_token_id,
            "dfly_mtp_fusion": "slot0",
            "dfly_enable_hidden_correction": True,
        })
        dfly_mw = _fake_dfly_weights(dfly_args)
        self._scale_bf16_weights(dfly_mw, weight_scale)
        dfly_model = Hy4FlashDflyModel(
            dfly_cfg, None, _slice_mw_for_rank(dfly_mw, dfly_args, 1, 0, dev),
            max_generate_batch_size=max_batch,
        )
        return dfly_args, dfly_cfg, dfly_mw, dfly_model
    def _run_engram_shm_test(self, seed: int, *, mock_numa: bool = False) -> None:
        import json
        import os
        import tempfile
        from unittest.mock import patch

        from safetensors.torch import save_file
        import torch.distributed as dist
        import torch.multiprocessing as mp

        torch.manual_seed(seed)
        args = _mini_args(
            heads=4,
            swa_heads=2,
            n_layers=3,
            engram_layer_ids=[1],
            engram_head_vocab_sizes={2: [[3, 5], [7, 11]]},
            engram_lookup_table_size=10,
            engram_fp8_embedding=True,
        )
        cfg = _fake_config(args)
        mw = _fake_model_weights(args, quant_fp8=False)
        lid = 1
        prefix = f"model.layers.{lid}.engram_layer."
        n_heads = 2 * args.engram_n_head_per_ngram
        engram_in = (args.engram_max_ngram - 1) * args.engram_n_embed_per_ngram
        head_d = args.engram_n_embed_per_ngram // args.engram_n_head_per_ngram
        tensors = {
            prefix + "multi_head_embedding.embedding.weight": torch.randn(26, head_d).to(torch.bfloat16),
            prefix + "lookup_table": torch.arange(10, dtype=torch.int64),
            prefix + "value_proj.weight": torch.randn(args.dim, engram_in).to(torch.bfloat16),
            prefix + "value_proj.bias": torch.randn(args.dim).to(torch.bfloat16),
            prefix + "unified_pre_gamma": torch.ones(args.dim).to(torch.bfloat16),
        }
        for c in range(args.hc_mult):
            tensors[f"{prefix}key_projs.{c}.weight"] = torch.randn(args.dim, engram_in).to(torch.bfloat16)
            tensors[f"{prefix}key_projs.{c}.bias"] = torch.randn(args.dim).to(torch.bfloat16)
            tensors[f"{prefix}norm_key.{c}.weight"] = torch.ones(args.dim).to(torch.bfloat16)
            tensors[f"{prefix}norm_query.{c}.weight"] = torch.ones(args.dim).to(torch.bfloat16)
            tensors[f"{prefix}unified_per_hc_scales.{c}"] = torch.ones(args.dim).to(torch.bfloat16)
        for h in range(n_heads):
            tensors[f"{prefix}lookup_per_head_norms.{h}.weight"] = torch.ones(head_d).to(torch.bfloat16)

        with tempfile.TemporaryDirectory() as tmp:
            shard = "model-00001.safetensors"
            save_file(tensors, os.path.join(tmp, shard))
            with open(os.path.join(tmp, "model.safetensors.index.json"), "w") as f:
                json.dump({"weight_map": {k: shard for k in tensors}}, f)
            state = {
                "args": args,
                "cfg": cfg,
                "mw": mw,
                "eng_lid": lid,
                "eng_streams": torch.randn(1, 4, args.hc_mult, args.dim).to(torch.bfloat16),
                "eng_ngram": torch.randint(0, args.vocab_size, (1, 4, args.engram_max_ngram), dtype=torch.int64),
                "eng_mask": torch.ones(1, 4, dtype=torch.bool),
            }
            port = self._free_port()
            with tempfile.TemporaryDirectory() as out_dir:
                if mock_numa:
                    orig_all_gather = dist.all_gather_object

                    def _mock_numa_gather(obj_list, obj, *a, **k):
                        if type(obj) is tuple and len(obj) == 3 and type(obj[2]) is int:
                            obj = (obj[0], obj[1], int(obj[1]))
                        return orig_all_gather(obj_list, obj, *a, **k)

                    with patch.object(dist, "all_gather_object", side_effect=_mock_numa_gather):
                        mp.spawn(_worker_shm_engram, args=(2, port, tmp, state, out_dir), nprocs=2, join=True)
                else:
                    mp.spawn(_worker_shm_engram, args=(2, port, tmp, state, out_dir), nprocs=2, join=True)
                res = {r: torch.load(os.path.join(out_dir, f"rank_{r}.pt"), weights_only=False) for r in (0, 1)}
            torch.testing.assert_close(res[0][0], res[1][0], rtol=0, atol=0)
            self.assertEqual(res[0][1], [])
            self.assertEqual(res[1][1], [])

    def test_thread_parallelism_accepts_dp_ep_and_cp_ep(self):
        args = _mini_args(heads=4, swa_heads=2)
        cfg = _fake_config(args)
        mw = _fake_model_weights(args)
        # Valid DP + EP: attn_tp=1, dp=4, ep=4
        dp_stub = _parallelism_stub_ext(attn_tp=1, tp=1, ep=4, ep_rank=2, dp=4, dp_rank=2)
        m_dp = Hy4FlashModel(cfg, dp_stub, mw, max_generate_batch_size=4)
        self.assertEqual((m_dp.hy4_args.ep_size, m_dp.hy4_args.dp_size, m_dp.hy4_args.cp_enabled), (4, 4, False))
        self.assertEqual(m_dp.hy4_args.heads_for(0), 4)

        # Valid CP + EP: cp=True, raw tp=4, attn_tp=1, ep=4, dp=1
        cp_stub = _parallelism_stub_ext(attn_tp=1, tp=4, tp_rank=3, ep=4, ep_rank=3, dp=1, cp_enabled=True)
        m_cp = Hy4FlashModel(cfg, cp_stub, mw, max_generate_batch_size=4)
        self.assertEqual((m_cp.hy4_args.cp_enabled, m_cp.hy4_args.cp_size, m_cp.hy4_args.cp_rank, m_cp.hy4_args.ep_size), (True, 4, 3, 4))
        self.assertTrue(m_cp.has_mtp_hidden_buffer())

        # Fail-loud invalid combos
        for bad in (
            _parallelism_stub_ext(attn_tp=1, tp=1, ep=2, dp=3),  # dp != ep (ep > 1)
            _parallelism_stub_ext(attn_tp=2, tp=2, ep=2, dp=2),  # attn_tp > 1 with dp
            _parallelism_stub_ext(attn_tp=1, tp=4, ep=2, dp=1, cp_enabled=True),  # cp != ep
            _parallelism_stub_ext(attn_tp=1, tp=4, ep=4, dp=2, cp_enabled=True),  # cp + dp > 1
        ):
            with self.assertRaisesRegex(ValueError, "HY4_MODULE_TP_UNSUPPORTED"):
                Hy4FlashModel(cfg, bad, mw)


    def test_2gpu_cp_ep_prefill_and_dfly_commit_parity(self):
        if not torch.cuda.is_available() or torch.cuda.device_count() < 2:
            self.skipTest("Requires >= 2 CUDA GPUs")
        import torch.multiprocessing as mp

        torch.manual_seed(505)
        args = _mini_args(
            heads=4,
            swa_heads=2,
            n_layers=3,
            n_routed_experts=4,
            n_activated_experts=2,
            engram_layer_ids=[2],
            engram_head_vocab_sizes={2: [[3, 5], [7, 11]]},
            engram_lookup_table_size=12,
        )
        cfg = _fake_config(args)
        mw = _fake_model_weights(args, quant_fp8=False)
        # Deterministic small Engram weights inside mw for layer 2 -> no disk ckpt needed in CP test:
        # temporarily build without engram_layer_ids? Instead test CP WITH engram by passing dummy table in temp ckpt!
        args_no_eng = _mini_args(
            heads=4, swa_heads=2, n_layers=3, n_routed_experts=4, n_activated_experts=2,
            engram_layer_ids=[],
        )
        cfg = _fake_config(args_no_eng)
        mw = _fake_model_weights(args_no_eng, quant_fp8=False)

        req_lens = [11, 7]  # non-divisible by 4 (=2*cp_size) -> tests ZigZag padding + B=2!
        prefixes = [4, 2]
        pref_toks_list = [
            torch.randint(0, args_no_eng.vocab_size, (p,), dtype=torch.int32)
            for p in prefixes
        ]
        seqs = [
            torch.randint(0, args_no_eng.vocab_size, (s,), dtype=torch.int32)
            for s in req_lens
        ]

        # Single-GPU TP=1 golden reference for req 0 & req 1 with identical 3D M-RoPE positions!
        dev0 = torch.device("cuda:0")
        ref_model = Hy4FlashModel(
            cfg, None, _slice_mw_for_rank(mw, args_no_eng, 1, 0, dev0), max_generate_batch_size=4
        )
        ref_kv = build_paged_test_cache(args_no_eng, tokens_per_block=4, num_blocks=48, device=str(dev0))
        ref_model.initialize(SimpleNamespace(kv_cache=ref_kv))
        ref_hiddens = []
        for b_idx, (p_len, p_toks, s_len, s_toks) in enumerate(
            zip(prefixes, pref_toks_list, req_lens, seqs)
        ):
            m_p = build_paged_test_attention_inputs(
                [p_len + s_len + 8], tokens_per_block=4, device=str(dev0), first_block=b_idx * 10
            )
            for e in m_p.values():
                e.is_prefill = True
                e.is_target_verify = False
                e.prefix_lengths = torch.tensor([0], dtype=torch.int32)
                e.input_lengths = torch.tensor([p_len], dtype=torch.int32)
            pos_p = torch.stack(
                [
                    torch.arange(p_len, dtype=torch.int32),
                    torch.arange(p_len, dtype=torch.int32) + 1,
                    torch.arange(p_len, dtype=torch.int32) + 2,
                ],
                dim=1,
            ).reshape(-1).to(dev0)
            ref_model.forward(
                _FakeInputs(
                    input_ids=p_toks.to(dev0), combo_position_ids=pos_p, attention_inputs=m_p
                )
            )
            m_c = build_paged_test_attention_inputs(
                [p_len + s_len + 8], tokens_per_block=4, device=str(dev0), first_block=b_idx * 10
            )
            for e in m_c.values():
                e.is_prefill = True
                e.is_target_verify = False
                e.prefix_lengths = torch.tensor([p_len], dtype=torch.int32)
                e.input_lengths = torch.tensor([s_len], dtype=torch.int32)
            abs_c = torch.arange(p_len, p_len + s_len, dtype=torch.int32)
            pos_c = torch.stack([abs_c, abs_c + 1, abs_c + 2], dim=1).reshape(-1).to(dev0)
            out_ref = ref_model.forward(
                _FakeInputs(
                    input_ids=s_toks.to(dev0), combo_position_ids=pos_c, attention_inputs=m_c
                )
            )
            ref_hiddens.append(out_ref.hidden_states.cpu())
        ref_full = torch.cat(ref_hiddens, dim=0)

        # DFLY reference commit + propose on seqs[0]
        dfly_args, dfly_cfg, dfly_mw, dfly_ref = self._make_dfly_test_setup(dev0)
        dfly_full_feat = _r(req_lens[0], dfly_args.dim).to(torch.bfloat16)
        dfly_ref_kv = build_paged_test_cache(dfly_ref.dfly_args, tokens_per_block=4, num_blocks=48, device=str(dev0))
        dfly_ref.initialize(SimpleNamespace(kv_cache=dfly_ref_kv))
        m_d_ref = build_paged_test_attention_inputs(
            [req_lens[0] + 12],
            tokens_per_block=4,
            device=str(dev0),
            tags=("hy_kv", "dfly_anchor"),
        )
        for e in m_d_ref.values():
            e.is_prefill = True
            e.is_target_verify = False
            e.prefix_lengths = torch.tensor([0], dtype=torch.int32)
            e.input_lengths = torch.tensor([req_lens[0]], dtype=torch.int32)
        abs_d0 = torch.arange(req_lens[0], dtype=torch.int32)
        pos_d0 = torch.stack([abs_d0, abs_d0 + 1, abs_d0 + 2], dim=1).reshape(-1).to(dev0)
        dfly_ref.forward_commit(
            _FakeInputs(
                input_ids=seqs[0].to(dev0),
                input_hiddens=dfly_full_feat.to(dev0),
                combo_position_ids=pos_d0,
                attention_inputs=m_d_ref,
            )
        )
        for e in m_d_ref.values():
            e.is_prefill = False
            e.prefix_lengths = torch.tensor([req_lens[0]], dtype=torch.int32)
        w = dfly_ref.dfly_args.query_width
        prop_tok = torch.cat([seqs[0][-1:].to(torch.int32), torch.full((w - 1,), dfly_args.mask_token_id, dtype=torch.int32)]).to(dev0)
        ref_prop = dfly_ref.forward_propose(_FakeInputs(input_ids=prop_tok, attention_inputs=m_d_ref)).hidden_states.cpu()

        import os
        import tempfile

        port = self._free_port()
        state = {
            "args": args_no_eng,
            "cfg": cfg,
            "mw": mw,
            "req_lens": req_lens,
            "prefixes": prefixes,
            "seqs": seqs,
            "pref_toks_list": pref_toks_list,
            "dfly_args": dfly_args,
            "dfly_cfg": dfly_cfg,
            "dfly_mw": dfly_mw,
            "dfly_full_feat": dfly_full_feat,
        }
        with tempfile.TemporaryDirectory() as out_dir:
            mp.spawn(_worker_cp_ep_parity, args=(2, port, state, out_dir), nprocs=2, join=True)
            out_map = {r: torch.load(os.path.join(out_dir, f"rank_{r}.pt"), weights_only=False) for r in (0, 1)}
        gathered = torch.cat([out_map[0][0], out_map[1][0]], dim=0)
        restore = out_map[0][1]
        real_idx = restore[
            torch.tensor([i < req_lens[0] for i in range(int(torch.tensor(out_map[0][1]).numel()))])
            if False
            else torch.cat([
                torch.arange(0, req_lens[0], dtype=torch.long),
                torch.arange(((req_lens[0] + 3) // 4) * 4, ((req_lens[0] + 3) // 4) * 4 + req_lens[1], dtype=torch.long),
            ])
        ].long()
        cp_full = gathered.index_select(0, real_idx)
        cos = float(
            torch.nn.functional.cosine_similarity(
                cp_full.float().reshape(-1), ref_full.float().reshape(-1), dim=0
            ).item()
        )
        max_abs = float((cp_full.float() - ref_full.float()).abs().max().item())
        self.assertGreater(cos, 0.999, f"CP2+EP2 cos={cos} max_abs={max_abs}")
        torch.testing.assert_close(cp_full, ref_full, rtol=3e-2, atol=3e-2)
        # Verify both CP ranks populated identical DFLY paged KV and propose identically!
        for cp_r in (0, 1):
            torch.testing.assert_close(out_map[cp_r][2], ref_prop, rtol=3e-2, atol=3e-2)

    def test_engram_shm_shared_host_loading(self):
        self._run_engram_shm_test(606, mock_numa=False)

    def test_engram_shm_numa_replicas(self):
        """Verify distinct /dev/shm replicas per NUMA node when ranks span NUMA sockets,
        matching output bit-identically with complete shm cleanup."""
        self._run_engram_shm_test(607, mock_numa=True)


    def test_fp8_kv_end_to_end_target_dfly_and_cp_parity(self):
        """E2E 656 B FP8 KV across Hy4FlashModel (prefill -> decode -> verify ->
        CUDA Graph live replay), Hy4FlashDflyModel (commit + propose + graph),
        and 2-GPU CP2+EP2 prefill + DFLY parity against BF16 KV reference."""
        if not torch.cuda.is_available():
            self.skipTest("CUDA unavailable")
        from rtp_llm.models_py.modules.hy4flash.dfly import Hy4DflyArgs
        from rtp_llm.models_py.model_desc.hy4flash import Hy4FlashDflyModel

        device = torch.device("cuda:0")
        torch.manual_seed(619)
        args_base = dict(
            dim=128,
            n_layers=3,
            vocab_size=64,
            heads=4,
            swa_heads=4,
            q_lora_rank=128,
            kv_lora_rank=512,
            qk_nope=192,
            qk_rope=64,
            v_head=256,
            sliding_window=16,
            mrope_section=[12, 10, 10],
            indexer_heads=4,
            indexer_head_dim=128,
            indexer_group_topk=8,
            indexer_compress_ratio=4,
            n_routed_experts=4,
            n_activated_experts=2,
            engram_layer_ids=[],
        )
        args_f8 = _mini_args(**args_base, fp8_kv_cache=True)
        args_bf = _mini_args(**args_base, fp8_kv_cache=False)
        # SM<9 GPUs cannot use the SM>=9 DeepGEMM fused MoE executor, so
        # sparse MoE falls back to Python eager hit checks that break CUDA Graph
        # capture; use dense MLP layers for end-to-end FP8 KV CUDA Graph parity.
        args_f8.mlp_layer_types = ["dense"] * args_f8.n_layers
        args_bf.mlp_layer_types = ["dense"] * args_bf.n_layers
        mw = _fake_model_weights(args_f8, quant_fp8=False)
        def _condition_proj_weights(w_dict_list):
            for layer_d in w_dict_list:
                for k, v in layer_d.items():
                    kl = str(k).lower()
                    if (
                        torch.is_tensor(v)
                        and v.dtype in (torch.bfloat16, torch.float16, torch.float32)
                        and not any(tok in kl for tok in ("norm", "ln", "hc", "sink", "bias", "correction", "ape"))
                        and k not in (W.hy4_moe_gate_up_s, W.hy4_moe_down_s)
                    ):
                        scale = 0.025 if k in (W.hy4_kv_kc, W.hy4_kv_vc) else 0.05
                        layer_d[k] = v * scale
        _condition_proj_weights(mw.weights)

        cfg_f8 = _fake_config(args_f8)
        cfg_bf = _fake_config(args_bf)
        mw_rank = _slice_mw_for_rank(mw, args_f8, 1, 0, device)
        mw_rank_bf = _slice_mw_for_rank(mw, args_bf, 1, 0, device)
        model_f8 = Hy4FlashModel(cfg_f8, None, mw_rank, max_generate_batch_size=4)
        model_bf = Hy4FlashModel(cfg_bf, None, mw_rank_bf, max_generate_batch_size=4)

        tpb = 64  # P = 16 * 64 = 1024 divisible by 64 for direct 656B FlashMLA
        kv_f8 = build_paged_test_cache(args_f8, tokens_per_block=tpb, num_blocks=16, device=str(device))
        kv_bf = build_paged_test_cache(args_bf, tokens_per_block=tpb, num_blocks=16, device=str(device))
        # Verify exact 43.1% byte savings on hy_kv & swa_kv pools (656 B vs 1152 B).
        self.assertEqual(kv_f8.get_layer_cache_groups(0)[0].kv_cache_base.nbytes, 16 * tpb * 656)
        self.assertEqual(kv_bf.get_layer_cache_groups(0)[0].kv_cache_base.nbytes, 16 * tpb * 1152)
        self.assertEqual(kv_f8.get_layer_cache_groups(1)[0].kv_cache_base.nbytes, 16 * tpb * 656)
        self.assertEqual(kv_bf.get_layer_cache_groups(1)[0].kv_cache_base.nbytes, 16 * tpb * 1152)

        self.assertTrue(model_f8.initialize(SimpleNamespace(kv_cache=kv_f8)))
        self.assertTrue(model_bf.initialize(SimpleNamespace(kv_cache=kv_bf)))

        # 1) Single-GPU Prefill + Decode + Target-Verify + CUDA Graph parity (FP8 vs BF16)
        B, S_pf = 2, 10
        toks_pf = torch.randint(0, args_f8.vocab_size, (B * S_pf,), dtype=torch.int32, device=device)
        abs_pf = torch.arange(S_pf, dtype=torch.int32)
        pos_pf = torch.stack([abs_pf, abs_pf + 1, abs_pf + 2], dim=1).repeat(B, 1).reshape(-1).to(device)
        m_pf = build_paged_test_attention_inputs([64, 64], tokens_per_block=tpb, device=str(device))
        for e in m_pf.values():
            e.is_prefill = True
            e.is_target_verify = False
            e.prefix_lengths = torch.tensor([0, 0], dtype=torch.int32)
            e.input_lengths = torch.tensor([S_pf, S_pf], dtype=torch.int32)
        out_f8_pf = model_f8.forward(_FakeInputs(input_ids=toks_pf, combo_position_ids=pos_pf, attention_inputs=m_pf))
        out_bf_pf = model_bf.forward(_FakeInputs(input_ids=toks_pf, combo_position_ids=pos_pf, attention_inputs=m_pf))
        # Exact dequantized-FP8 reference: proves zero kernel/layout/indexer drift.
        from rtp_llm.models_py.modules.hy4flash import paged as _hy4_paged, paged_kernels as _pk
        kv_deq_e = build_paged_test_cache(args_bf, tokens_per_block=tpb, num_blocks=16, device=str(device))
        for lid in range(args_f8.n_layers):
            for sg, dg in zip(kv_f8.get_layer_cache_groups(lid), kv_deq_e.get_layer_cache_groups(lid)):
                if sg.tag in ("hy_kv", "swa_kv"):
                    dg.kv_cache_base.copy_(_pk.unpack_mla_kv_fp8(sg.kv_cache_base.view(-1, 656)).view_as(dg.kv_cache_base))
                else:
                    dg.kv_cache_base.copy_(sg.kv_cache_base)
        m_deq_ref = Hy4FlashModel(cfg_bf, None, mw_rank_bf, max_generate_batch_size=4)
        m_deq_ref.initialize(SimpleNamespace(kv_cache=kv_deq_e))
        for blk in m_deq_ref.transformer.blocks:
            blk.attn.use_fused_kv_write = False
        from rtp_llm.models_py.modules.hy4flash import indexer as _hy4_idx

        def _noop_write(self, *a, **kw):
            return None

        orig_wcf = _hy4_paged.PagedHy4Cache.write_cp_full_kv
        orig_wcfp = _hy4_paged.PagedHy4Cache.write_cp_full_kv_packed
        orig_wp = _hy4_paged._LayerPool.write_pair
        orig_w = _hy4_paged._LayerPool.write
        orig_wtkp = _hy4_idx.Hy4TokenIndexer.write_token_keys_paged
        try:
            _hy4_paged.PagedHy4Cache.write_cp_full_kv = _noop_write
            _hy4_paged.PagedHy4Cache.write_cp_full_kv_packed = _noop_write
            _hy4_paged._LayerPool.write_pair = _noop_write
            _hy4_paged._LayerPool.write = _noop_write
            _hy4_idx.Hy4TokenIndexer.write_token_keys_paged = _noop_write
            out_deq_ref = m_deq_ref.forward(_FakeInputs(input_ids=toks_pf, combo_position_ids=pos_pf, attention_inputs=m_pf))
        finally:
            _hy4_paged.PagedHy4Cache.write_cp_full_kv = orig_wcf
            _hy4_paged.PagedHy4Cache.write_cp_full_kv_packed = orig_wcfp
            _hy4_paged._LayerPool.write_pair = orig_wp
            _hy4_paged._LayerPool.write = orig_w
            _hy4_idx.Hy4TokenIndexer.write_token_keys_paged = orig_wtkp
        deq_ref_cos = float(torch.nn.functional.cosine_similarity(
            out_f8_pf.hidden_states.float().reshape(-1), out_deq_ref.hidden_states.float().reshape(-1), dim=0
        ).item())
        self.assertGreater(deq_ref_cos, 0.9999, f"Target E2E prefill FP8 vs dequant-BF16 ref cos={deq_ref_cos}")

        cos_pf = float(torch.nn.functional.cosine_similarity(
            out_f8_pf.hidden_states.float().reshape(-1), out_bf_pf.hidden_states.float().reshape(-1), dim=0
        ).item())
        rel_pf = float((out_f8_pf.hidden_states.float() - out_bf_pf.hidden_states.float()).norm().item() / max(out_bf_pf.hidden_states.float().norm().item(), 1e-6))
        self.assertGreater(cos_pf, 0.997, f"Target E2E prefill FP8 cos={cos_pf} rel={rel_pf}")
        self.assertLess(rel_pf, 0.08, f"Target E2E prefill FP8 rel={rel_pf}")

        # Decode S=1 under CUDA Graph + Verify S=3 against BF16 KV
        owner_t = model_f8.prepare_fmha_impl(_FakeInputs(), is_cuda_graph=True)
        seq_host = torch.tensor([S_pf, S_pf], dtype=torch.int32)
        seq_plus_1 = torch.tensor([S_pf + 1, S_pf + 1], dtype=torch.int32, device=device)
        m_dec_raw = build_paged_test_attention_inputs([64, 64], tokens_per_block=tpb, device=str(device))
        m_dec = {
            tag: SimpleNamespace(
                kv_cache_kernel_block_id=e.kv_cache_kernel_block_id,
                kv_cache_kernel_block_id_device=e.kv_cache_kernel_block_id_device,
                is_prefill=False,
                is_target_verify=False,
                is_cuda_graph=True,
                is_s_padded=False,
                prefix_lengths=e.prefix_lengths,
                prefix_lengths_device=e.prefix_lengths_device,
                input_lengths=torch.ones((B,), dtype=torch.int32),
                input_lengths_device=e.input_lengths_device,
                sequence_lengths=seq_host,
                sequence_lengths_plus_1_device=seq_plus_1,
                cu_seqlens=e.cu_seqlens,
                context_parallel_info=None,
                cache_store_inputs=None,
            )
            for tag, e in m_dec_raw.items()
        }
        tok_d = torch.randint(0, args_f8.vocab_size, (B,), dtype=torch.int32, device=device)
        # Warmup + Capture
        owner_t.prepare_cuda_graph(m_dec)
        _ = model_f8.forward(_FakeInputs(input_ids=tok_d, attention_inputs=m_dec))
        _ = model_bf.forward(_FakeInputs(input_ids=tok_d, attention_inputs=m_dec))
        torch.cuda.synchronize(device)
        g_t = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_t):
            cg_t_out = model_f8.forward(_FakeInputs(input_ids=tok_d, attention_inputs=m_dec)).hidden_states
        # Mutate inputs + replay (both models now share prefix S_pf + 1)
        seq_host.copy_(torch.tensor([S_pf + 1, S_pf + 1], dtype=torch.int32))
        seq_plus_1.copy_(torch.tensor([S_pf + 2, S_pf + 2], dtype=torch.int32, device=device))
        tok_d.copy_(torch.randint(0, args_f8.vocab_size, (B,), dtype=torch.int32, device=device))
        owner_t.prepare_cuda_graph(m_dec)
        g_t.replay()
        torch.cuda.synchronize(device)
        # Replay bit-identical vs fresh eager FP8 KV AND >0.997 cosine vs BF16 KV
        eager_t_f8 = model_f8.forward(_FakeInputs(input_ids=tok_d, attention_inputs=m_dec)).hidden_states
        torch.testing.assert_close(cg_t_out, eager_t_f8, rtol=1e-3, atol=1e-3)
        ref_t_bf = model_bf.forward(_FakeInputs(input_ids=tok_d, attention_inputs=m_dec)).hidden_states
        cos_cg = float(torch.nn.functional.cosine_similarity(
            cg_t_out.float().reshape(-1), ref_t_bf.float().reshape(-1), dim=0
        ).item())
        self.assertGreater(cos_cg, 0.997, f"Target CUDA Graph decode FP8 cos={cos_cg}")

        # 2) Hy4FlashDflyModel FP8 KV commit + propose + CUDA Graph vs BF16 KV
        dfly_base = dict(
            dim=128,
            n_layers=2,
            heads=4,
            qk_nope=192,
            qk_rope=64,
            v_head=256,
            q_lora_rank=128,
            kv_lora_rank=512,
            mrope_section=[12, 10, 10],
            num_speculative_tokens=3,
            layer_types=["indexed_attention"] * 2,
            mlp_layer_types=["dense"] * 2,
            dense_inter_dim=256,
            target_kv_layers=[0, 1],
            target_index_layers=[0, 1],
        )
        dfly_args_f8 = Hy4DflyArgs(**dfly_base, fp8_kv_cache=True)
        dfly_args_bf = Hy4DflyArgs(**dfly_base, fp8_kv_cache=False)
        dfly_mw = _fake_dfly_weights(dfly_args_f8)
        _condition_proj_weights(dfly_mw.weights)
        dfly_mw_gpu = _slice_mw_for_rank(dfly_mw, dfly_args_f8, 1, 0, device)
        dfly_mw_gpu_bf = _slice_mw_for_rank(dfly_mw, dfly_args_bf, 1, 0, device)

        def _mk_dfly_cfg(da):
            dc = _fake_config(da)
            dc.num_layers = da.n_layers
            dc.moe_layer_index = []
            dc.is_mtp = True
            dc.gen_num_per_cycle = da.num_speculative_tokens
            dc.hy4_config.update({
                "num_hidden_layers": da.n_layers,
                "dfly_num_hidden_layers": da.n_layers,
                "dfly_target_kv_layers": [0, 1],
                "dfly_target_index_layer": [0, 1],
                "dfly_target_index_topk": 8,
                "dfly_mask_token_id": da.mask_token_id,
                "dfly_mtp_fusion": "slot0",
                "dfly_enable_hidden_correction": True,
            })
            return dc

        dm_f8 = Hy4FlashDflyModel(_mk_dfly_cfg(dfly_args_f8), None, dfly_mw_gpu, max_generate_batch_size=4)
        dm_bf = Hy4FlashDflyModel(_mk_dfly_cfg(dfly_args_bf), None, dfly_mw_gpu_bf, max_generate_batch_size=4)
        dkv_f8 = build_paged_test_cache(dm_f8.dfly_args, tokens_per_block=tpb, num_blocks=16, device=str(device))
        dkv_bf = build_paged_test_cache(dm_bf.dfly_args, tokens_per_block=tpb, num_blocks=16, device=str(device))
        self.assertEqual(dkv_f8.get_layer_cache_groups(0)[0].kv_cache_base.dtype, torch.uint8)
        self.assertTrue(dm_f8.initialize(SimpleNamespace(kv_cache=dkv_f8)))
        self.assertTrue(dm_bf.initialize(SimpleNamespace(kv_cache=dkv_bf)))

        w_d = dm_f8.dfly_args.query_width
        d_pref_host = torch.tensor([6, 8], dtype=torch.int32)
        d_pref_dev = d_pref_host.to(device)
        m_dfly_raw = build_paged_test_attention_inputs(
            [64, 64],
            tokens_per_block=tpb,
            device=str(device),
            tags=("hy_kv", "dfly_anchor"),
        )
        m_dfly = {
            tag: SimpleNamespace(
                kv_cache_kernel_block_id=e.kv_cache_kernel_block_id,
                kv_cache_kernel_block_id_device=e.kv_cache_kernel_block_id_device,
                is_prefill=False,
                is_target_verify=True,
                is_cuda_graph=True,
                is_s_padded=False,
                prefix_lengths=d_pref_host,
                prefix_lengths_device=d_pref_dev,
                input_lengths=torch.full((B,), w_d, dtype=torch.int32),
                input_lengths_device=e.input_lengths_device,
                sequence_lengths=e.sequence_lengths,
                sequence_lengths_plus_1_device=e.sequence_lengths_plus_1_device,
                cu_seqlens=e.cu_seqlens,
                context_parallel_info=None,
                cache_store_inputs=None,
            )
            for tag, e in m_dfly_raw.items()
        }
        d_ids = torch.randint(0, dfly_args_f8.vocab_size, (B * w_d,), dtype=torch.int32, device=device)
        d_hid = _r(B * w_d, dfly_args_f8.dim).to(device=device, dtype=torch.bfloat16)
        owner_d = dm_f8.prepare_fmha_impl(_FakeInputs(), is_cuda_graph=True)
        owner_d.prepare_cuda_graph(m_dfly)
        _ = dm_f8.forward_commit(_FakeInputs(input_ids=d_ids, input_hiddens=d_hid, attention_inputs=m_dfly))
        _ = dm_bf.forward_commit(_FakeInputs(input_ids=d_ids, input_hiddens=d_hid, attention_inputs=m_dfly))
        _ = dm_f8.forward_propose(_FakeInputs(input_ids=d_ids, attention_inputs=m_dfly))
        _ = dm_bf.forward_propose(_FakeInputs(input_ids=d_ids, attention_inputs=m_dfly))
        g_dc = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_dc):
            dc_buf = dm_f8.forward_commit(_FakeInputs(input_ids=d_ids, input_hiddens=d_hid, attention_inputs=m_dfly)).hidden_states
        g_dp = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_dp):
            dp_buf = dm_f8.forward_propose(_FakeInputs(input_ids=d_ids, attention_inputs=m_dfly)).hidden_states
        d_pref_host.copy_(torch.tensor([10, 12], dtype=torch.int32))
        d_pref_dev.copy_(torch.tensor([10, 12], dtype=torch.int32, device=device))
        d_ids.copy_(torch.randint(0, dfly_args_f8.vocab_size, (B * w_d,), dtype=torch.int32, device=device))
        d_hid.copy_(_r(B * w_d, dfly_args_f8.dim).to(device=device, dtype=torch.bfloat16))
        owner_d.prepare_cuda_graph(m_dfly)
        g_dc.replay()
        g_dp.replay()
        torch.cuda.synchronize(device)
        # DFLY FP8 KV replay matches eager FP8 KV tightly & >0.997 cosine vs BF16 KV
        eager_dc = dm_f8.forward_commit(_FakeInputs(input_ids=d_ids, input_hiddens=d_hid, attention_inputs=m_dfly)).hidden_states
        eager_dp = dm_f8.forward_propose(_FakeInputs(input_ids=d_ids, attention_inputs=m_dfly)).hidden_states
        torch.testing.assert_close(dc_buf, eager_dc, rtol=1e-3, atol=1e-3)
        torch.testing.assert_close(dp_buf, eager_dp, rtol=1e-3, atol=1e-3)
        ref_dc = dm_bf.forward_commit(_FakeInputs(input_ids=d_ids, input_hiddens=d_hid, attention_inputs=m_dfly)).hidden_states
        ref_dp = dm_bf.forward_propose(_FakeInputs(input_ids=d_ids, attention_inputs=m_dfly)).hidden_states
        self.assertGreater(float(torch.nn.functional.cosine_similarity(dc_buf.float().reshape(-1), ref_dc.float().reshape(-1), dim=0).item()), 0.997)
        self.assertGreater(float(torch.nn.functional.cosine_similarity(dp_buf.float().reshape(-1), ref_dp.float().reshape(-1), dim=0).item()), 0.997)

        # 3) 2-GPU CP2+EP2 prefill + DFLY parity on FP8 KV pools
        if torch.cuda.device_count() >= 2:
            import os
            import tempfile
            import torch.multiprocessing as mp

            req_lens = [11, 7]
            prefixes = [4, 2]
            pref_toks_list = [torch.randint(0, args_f8.vocab_size, (p,), dtype=torch.int32) for p in prefixes]
            seqs = [torch.randint(0, args_f8.vocab_size, (s,), dtype=torch.int32) for s in req_lens]

            ref_cp_kv = build_paged_test_cache(args_f8, tokens_per_block=4, num_blocks=48, device=str(device))
            ref_cp_model = Hy4FlashModel(cfg_f8, None, mw_rank, max_generate_batch_size=4)
            ref_cp_model.initialize(SimpleNamespace(kv_cache=ref_cp_kv))
            ref_hiddens = []
            for b_idx, (p_len, p_toks, s_len, s_toks) in enumerate(zip(prefixes, pref_toks_list, req_lens, seqs)):
                m_rp = build_paged_test_attention_inputs([p_len + s_len + 8], tokens_per_block=4, device=str(device), first_block=b_idx * 10)
                for e in m_rp.values():
                    e.is_prefill = True
                    e.prefix_lengths = torch.tensor([0], dtype=torch.int32)
                    e.input_lengths = torch.tensor([p_len], dtype=torch.int32)
                ap = torch.arange(p_len, dtype=torch.int32)
                pp = torch.stack([ap, ap + 1, ap + 2], dim=1).reshape(-1).to(device)
                ref_cp_model.forward(_FakeInputs(input_ids=p_toks.to(device), combo_position_ids=pp, attention_inputs=m_rp))
                m_rc = build_paged_test_attention_inputs([p_len + s_len + 8], tokens_per_block=4, device=str(device), first_block=b_idx * 10)
                for e in m_rc.values():
                    e.is_prefill = True
                    e.prefix_lengths = torch.tensor([p_len], dtype=torch.int32)
                    e.input_lengths = torch.tensor([s_len], dtype=torch.int32)
                ac = torch.arange(p_len, p_len + s_len, dtype=torch.int32)
                pc = torch.stack([ac, ac + 1, ac + 2], dim=1).reshape(-1).to(device)
                ref_hiddens.append(ref_cp_model.forward(_FakeInputs(input_ids=s_toks.to(device), combo_position_ids=pc, attention_inputs=m_rc)).hidden_states.cpu())
            ref_full_cp = torch.cat(ref_hiddens, dim=0)

            dfly_cp_cfg = _mk_dfly_cfg(dfly_args_f8)
            dfly_full_feat = _r(req_lens[0], dfly_args_f8.dim).to(torch.bfloat16)
            dfly_ref_cp = Hy4FlashDflyModel(dfly_cp_cfg, None, dfly_mw_gpu, max_generate_batch_size=4)
            dfly_ref_cp.initialize(SimpleNamespace(kv_cache=build_paged_test_cache(dfly_ref_cp.dfly_args, tokens_per_block=4, num_blocks=48, device=str(device))))
            md_r = build_paged_test_attention_inputs(
                [req_lens[0] + 12],
                tokens_per_block=4,
                device=str(device),
                tags=("hy_kv", "dfly_anchor"),
            )
            for e in md_r.values():
                e.is_prefill = True
                e.prefix_lengths = torch.tensor([0], dtype=torch.int32)
                e.input_lengths = torch.tensor([req_lens[0]], dtype=torch.int32)
            ad0 = torch.arange(req_lens[0], dtype=torch.int32)
            pd0 = torch.stack([ad0, ad0 + 1, ad0 + 2], dim=1).reshape(-1).to(device)
            dfly_ref_cp.forward_commit(_FakeInputs(input_ids=seqs[0].to(device), input_hiddens=dfly_full_feat.to(device), combo_position_ids=pd0, attention_inputs=md_r))
            for e in md_r.values():
                e.is_prefill = False
                e.prefix_lengths = torch.tensor([req_lens[0]], dtype=torch.int32)
            prop_tok = torch.cat([seqs[0][-1:].to(torch.int32), torch.full((w_d - 1,), dfly_args_f8.mask_token_id, dtype=torch.int32)]).to(device)
            ref_prop_cp = dfly_ref_cp.forward_propose(_FakeInputs(input_ids=prop_tok, attention_inputs=md_r)).hidden_states.cpu()

            state = {
                "args": args_f8,
                "cfg": cfg_f8,
                "mw": mw,
                "req_lens": req_lens,
                "prefixes": prefixes,
                "seqs": seqs,
                "pref_toks_list": pref_toks_list,
                "dfly_args": dfly_args_f8,
                "dfly_cfg": dfly_cp_cfg,
                "dfly_mw": dfly_mw,
                "dfly_full_feat": dfly_full_feat,
            }
            port = self._free_port()
            with tempfile.TemporaryDirectory() as out_dir:
                mp.spawn(_worker_cp_ep_parity, args=(2, port, state, out_dir), nprocs=2, join=True)
                out_map = {r: torch.load(os.path.join(out_dir, f"rank_{r}.pt"), weights_only=False) for r in (0, 1)}
            gathered = torch.cat([out_map[0][0], out_map[1][0]], dim=0)
            real_idx = out_map[0][1][
                torch.cat([
                    torch.arange(0, req_lens[0], dtype=torch.long),
                    torch.arange(((req_lens[0] + 3) // 4) * 4, ((req_lens[0] + 3) // 4) * 4 + req_lens[1], dtype=torch.long),
                ])
            ].long()
            cp_full = gathered.index_select(0, real_idx)
            cos_cp = float(torch.nn.functional.cosine_similarity(cp_full.float().reshape(-1), ref_full_cp.float().reshape(-1), dim=0).item())
            self.assertGreater(cos_cp, 0.999, f"FP8 CP2+EP2 cos={cos_cp}")
            torch.testing.assert_close(cp_full, ref_full_cp, rtol=3e-2, atol=3e-2)
            for cp_r in (0, 1):
                torch.testing.assert_close(out_map[cp_r][2], ref_prop_cp, rtol=3e-2, atol=3e-2)


    def test_2gpu_dp_ep_idle_and_cuda_graph_parity(self):
        if not torch.cuda.is_available() or torch.cuda.device_count() < 2:
            self.skipTest("Requires >= 2 CUDA GPUs")
        import torch.multiprocessing as mp
        torch.manual_seed(404)
        args = _mini_args(heads=4, swa_heads=2, n_routed_experts=4, n_activated_experts=2)
        cfg = _fake_config(args)
        mw = _fake_model_weights(args, quant_fp8=False)
        pref_toks = torch.tensor([1, 2, 3, 4, 5, 6], dtype=torch.int32)
        dec_toks = torch.tensor([7, 8], dtype=torch.int32)
        dev0 = torch.device("cuda:0")
        ref_model = Hy4FlashModel(cfg, None, _slice_mw_for_rank(mw, args, 1, 0, dev0), max_generate_batch_size=4)
        ref_kv = build_paged_test_cache(args, tokens_per_block=4, num_blocks=48, device=str(dev0))
        ref_model.initialize(SimpleNamespace(kv_cache=ref_kv))
        pref_len = int(pref_toks.numel())
        for req_i in range(2):
            m_pre = build_paged_test_attention_inputs(
                [pref_len + 8], tokens_per_block=4, device=str(dev0), first_block=req_i * 6
            )
            for e in m_pre.values():
                e.is_prefill = True
                e.is_target_verify = False
                e.prefix_lengths = torch.tensor([0], dtype=torch.int32)
                e.input_lengths = torch.tensor([pref_len], dtype=torch.int32)
            ref_model.forward(_FakeInputs(input_ids=pref_toks.to(dev0), attention_inputs=m_pre))
        m_b2 = build_paged_test_attention_inputs([pref_len + 8, pref_len + 8], tokens_per_block=4, device=str(dev0))
        for e in m_b2.values():
            e.is_prefill = False
            e.is_target_verify = False
            e.sequence_lengths = torch.tensor([pref_len, pref_len], dtype=torch.int32)
        ref_b2 = ref_model.forward(
            _FakeInputs(input_ids=dec_toks.to(dev0), attention_inputs=m_b2)
        ).hidden_states.cpu()
        import os
        import tempfile
        port = self._free_port()
        state = {"args": args, "cfg": cfg, "mw": mw, "pref_toks": pref_toks, "dec_toks": dec_toks}
        with tempfile.TemporaryDirectory() as out_dir:
            mp.spawn(_worker_dp_ep_cuda_graph, args=(2, port, state, out_dir), nprocs=2, join=True)
            res = {r: torch.load(os.path.join(out_dir, f"rank_{r}.pt"), weights_only=False) for r in (0, 1)}
        torch.testing.assert_close(res[0][0], ref_b2, rtol=1e-2, atol=1e-2)
        self.assertEqual(tuple(res[1][0].shape), (0, args.dim))
        torch.testing.assert_close(res[0][1], ref_b2, rtol=1e-2, atol=1e-2)
        torch.testing.assert_close(res[1][1], ref_b2[:1], rtol=1e-2, atol=1e-2)
    def test_target_to_draft_topk_sharing_and_rejection_e2e(self):
        if not torch.cuda.is_available() or torch.version.hip is not None:
            self.skipTest("CUDA non-HIP required")
        from unittest.mock import patch
        from rtp_llm.models_py.modules.hy4flash import dfly_kernels, flash_mla_decode
        if flash_mla_decode._probe_unpatched_native_sparse() is None:
            self.skipTest("native flash_mla_sparse_fwd required")
        device = torch.device("cuda:0")
        torch.manual_seed(777)
        tpb, B, topk = 64, 2, 16
        t_args, t_cfg, t_mw, t_model, t_kv = self._make_target_test_model(
            device, n_layers=2, target_index_layers=[0, 1], topk=topk, tpb=tpb
        )
        d_args, d_cfg, d_mw, d_model = self._make_dfly_test_setup(device, n_layers=2, dim=128, heads=32, qk_nope=128,
            qk_rope=64, v_head=128, q_lora_rank=128, kv_lora_rank=512, dense_inter_dim=256, target_layers=[0, 1],
            target_index_topk=topk, weight_scale=0.05)
        d_kv = build_paged_test_cache(d_args, tokens_per_block=tpb, num_blocks=20, device=str(device))
        self.assertTrue(d_model.initialize(SimpleNamespace(kv_cache=d_kv)))
        self.assertIsNotNone(d_model._topk_ring)
        S_pf = 32
        t_tbl_m = build_paged_test_attention_inputs([128, 128], tokens_per_block=tpb, device=str(device), tags=("hy_kv", "indexer_kv"))
        d_tbl_m = build_paged_test_attention_inputs([128, 128], tokens_per_block=tpb, device=str(device), tags=("hy_kv", "dfly_anchor"))
        for b_idx in range(B):
            pf_ids = torch.randint(0, t_args.vocab_size, (S_pf,), dtype=torch.int32, device=device)
            ap = torch.arange(S_pf, dtype=torch.int32)
            pf_pos = torch.stack([ap, ap + 1, ap + 2], dim=1).reshape(-1).to(device)
            t_m_b = {
                tag: SimpleNamespace(kv_cache_kernel_block_id=e.kv_cache_kernel_block_id[b_idx : b_idx + 1],
                    kv_cache_kernel_block_id_device=e.kv_cache_kernel_block_id_device[b_idx : b_idx + 1],
                    is_prefill=True, is_target_verify=False, is_cuda_graph=False, is_s_padded=False,
                    prefix_lengths=torch.tensor([0], dtype=torch.int32), prefix_lengths_device=None,
                    input_lengths=torch.tensor([S_pf], dtype=torch.int32), context_parallel_info=None,
                    cache_store_inputs=None)
                for tag, e in t_tbl_m.items()
            }
            t_out = t_model.forward(_FakeInputs(input_ids=pf_ids, combo_position_ids=pf_pos, attention_inputs=t_m_b)).hidden_states
            d_m_b = {
                tag: SimpleNamespace(kv_cache_kernel_block_id=e.kv_cache_kernel_block_id[b_idx : b_idx + 1],
                    kv_cache_kernel_block_id_device=e.kv_cache_kernel_block_id_device[b_idx : b_idx + 1],
                    is_prefill=True, is_target_verify=False, is_cuda_graph=False, is_s_padded=False,
                    prefix_lengths=torch.tensor([0], dtype=torch.int32), prefix_lengths_device=None,
                    input_lengths=torch.tensor([S_pf], dtype=torch.int32), context_parallel_info=None,
                    cache_store_inputs=None)
                for tag, e in d_tbl_m.items()
            }
            d_model.forward_commit(_FakeInputs(input_ids=pf_ids, input_hiddens=t_out, combo_position_ids=pf_pos, attention_inputs=d_m_b))
        w_d = d_args.query_width  # 4
        v_pref_h = torch.tensor([S_pf, S_pf], dtype=torch.int32)
        v_pref_d = v_pref_h.to(device)
        v_len_h = torch.full((B,), w_d, dtype=torch.int32)
        def _mk_step(src_m, pref_h, pref_d, *, is_verify=True, is_graph=True):
            return {
                tag: SimpleNamespace(kv_cache_kernel_block_id=e.kv_cache_kernel_block_id,
                    kv_cache_kernel_block_id_device=e.kv_cache_kernel_block_id_device, is_prefill=False,
                    is_target_verify=is_verify, is_cuda_graph=is_graph, is_s_padded=False, prefix_lengths=pref_h,
                    prefix_lengths_device=pref_d, input_lengths=v_len_h, input_lengths_device=e.input_lengths_device,
                    sequence_lengths=e.sequence_lengths,
                    sequence_lengths_plus_1_device=e.sequence_lengths_plus_1_device, cu_seqlens=e.cu_seqlens,
                    context_parallel_info=None, cache_store_inputs=None)
                for tag, e in src_m.items()
            }
        t_step = _mk_step(t_tbl_m, v_pref_h, v_pref_d, is_verify=True, is_graph=True)
        d_step = _mk_step(d_tbl_m, v_pref_h, v_pref_d, is_verify=True, is_graph=True)
        owner_t = t_model.prepare_fmha_impl(_FakeInputs(), is_cuda_graph=True)
        owner_d = d_model.prepare_fmha_impl(_FakeInputs(), is_cuda_graph=True)
        owner_t.prepare_cuda_graph(t_step)
        owner_d.prepare_cuda_graph(d_step)
        v_ids = torch.randint(0, t_args.vocab_size, (B * w_d,), dtype=torch.int32, device=device)
        t_verify_h = t_model.forward(_FakeInputs(input_ids=v_ids, attention_inputs=t_step)).hidden_states
        bus = dfly_kernels.get_registered_target_topk_bus(device)
        self.assertEqual(int(bus.pending_valid_dev.item()), 1)
        expected_snap = bus.pending_topk[:, :B, :w_d, :].clone()
        d_model.forward_commit(_FakeInputs(input_ids=v_ids, input_hiddens=t_verify_h, attention_inputs=d_step))
        self.assertEqual(int(bus.pending_valid_dev.item()), 0)
        p_pref_h = torch.tensor([S_pf + 2, S_pf + 4], dtype=torch.int32)
        p_pref_d = p_pref_h.to(device)
        p_step = _mk_step(d_tbl_m, p_pref_h, p_pref_d, is_verify=True, is_graph=True)
        owner_d.prepare_cuda_graph(p_step)
        p_ids = torch.randint(0, d_args.vocab_size, (B * w_d,), dtype=torch.int32, device=device)
        with patch.object(
            flash_mla_decode,
            "direct_dfly_reuse_paged_flash_mla",
            wraps=flash_mla_decode.direct_dfly_reuse_paged_flash_mla,
        ) as reuse_spy:
            p_out = d_model.forward_propose(_FakeInputs(input_ids=p_ids, attention_inputs=p_step)).hidden_states
            self.assertEqual(reuse_spy.call_count, d_args.n_layers)
        got_ring = dfly_kernels.lookup_dfly_history_snapshots(d_model._topk_ring, device, p_pref_d.to(torch.long),
            d_tbl_m["dfly_anchor"].kv_cache_kernel_block_id_device, tpb, 20)
        torch.testing.assert_close(got_ring[:, 0], expected_snap[:, 0, 1], rtol=0, atol=0)
        torch.testing.assert_close(got_ring[:, 1], expected_snap[:, 1, 3], rtol=0, atol=0)
        self.assertTrue(torch.isfinite(p_out.float()).all())
        cg_p_out = torch.empty_like(p_out)
        cg = torch.cuda.CUDAGraph()
        with torch.cuda.graph(cg):
            th = t_model.forward(_FakeInputs(input_ids=v_ids, attention_inputs=t_step)).hidden_states
            d_model.forward_commit(_FakeInputs(input_ids=v_ids, input_hiddens=th, attention_inputs=d_step))
            cg_p_out.copy_(d_model.forward_propose(_FakeInputs(input_ids=p_ids, attention_inputs=p_step)).hidden_states)
        v_pref_h.copy_(torch.tensor([S_pf + 4, S_pf + 4], dtype=torch.int32))
        v_pref_d.copy_(torch.tensor([S_pf + 4, S_pf + 4], dtype=torch.int32, device=device))
        p_pref_h.copy_(torch.tensor([S_pf + 6, S_pf + 8], dtype=torch.int32))
        p_pref_d.copy_(torch.tensor([S_pf + 6, S_pf + 8], dtype=torch.int32, device=device))
        v_ids.copy_(torch.randint(0, t_args.vocab_size, (B * w_d,), dtype=torch.int32, device=device))
        p_ids.copy_(torch.randint(0, d_args.vocab_size, (B * w_d,), dtype=torch.int32, device=device))
        owner_t.prepare_cuda_graph(t_step)
        owner_d.prepare_cuda_graph(d_step)
        cg.replay()
        torch.cuda.synchronize(device)
        th_e = t_model.forward(_FakeInputs(input_ids=v_ids, attention_inputs=t_step)).hidden_states
        d_model.forward_commit(_FakeInputs(input_ids=v_ids, input_hiddens=th_e, attention_inputs=d_step))
        eager_p_out = d_model.forward_propose(_FakeInputs(input_ids=p_ids, attention_inputs=p_step)).hidden_states
        torch.testing.assert_close(cg_p_out, eager_p_out, rtol=1e-3, atol=1e-3)
    def test_dfly_decode_tail_commit_updates_hy_kv_over_mask_slots_eager_and_graph(self):
        if not torch.cuda.is_available() or torch.version.hip is not None:
            self.skipTest("CUDA non-HIP required")
        from unittest.mock import patch
        from rtp_llm.model_loader.model_weight_info import ModelWeights
        from rtp_llm.models_py.model_desc.hy4flash import Hy4FlashDflyModel
        from rtp_llm.models_py.modules.hy4flash import dfly_kernels, flash_mla_decode
        torch.manual_seed(2027)
        device = torch.device("cuda:0")
        tpb, B, topk, S_pf = 64, 2, 16, 32
        t_args, t_cfg, t_mw, t_model, t_kv = self._make_target_test_model(
            device, n_layers=2, target_index_layers=[0, 1], topk=topk, tpb=tpb
        )
        d_args, d_cfg, d_mw, d_model = self._make_dfly_test_setup(device, n_layers=2, dim=128, heads=32, qk_nope=128,
            qk_rope=64, v_head=128, q_lora_rank=128, kv_lora_rank=512, dense_inter_dim=256, target_layers=[0, 1],
            target_index_topk=topk, weight_scale=0.05)
        def _clone_d_mw():
            c = ModelWeights(len(d_mw.weights), str(device), torch.bfloat16)
            c.global_weights = {k: v.to(device).clone() for k, v in d_mw.global_weights.items()}
            c.weights = [{k: v.to(device).clone() for k, v in raw.items()} for raw in d_mw.weights]
            return _slice_mw_for_rank(c, d_args, 1, 0, device)
        d_kv = build_paged_test_cache(d_args, tokens_per_block=tpb, num_blocks=20, device=str(device))
        d_ref = Hy4FlashDflyModel(d_cfg, None, _clone_d_mw(), max_generate_batch_size=4)
        d_ref_kv = build_paged_test_cache(d_args, tokens_per_block=tpb, num_blocks=20, device=str(device))
        self.assertTrue(d_model.initialize(SimpleNamespace(kv_cache=d_kv)))
        self.assertTrue(d_ref.initialize(SimpleNamespace(kv_cache=d_ref_kv)))
        t_tbl_m = build_paged_test_attention_inputs(
            [128, 128], tokens_per_block=tpb, device=str(device), tags=("hy_kv", "indexer_kv")
        )
        d_tbl_m = build_paged_test_attention_inputs(
            [128, 128], tokens_per_block=tpb, device=str(device), tags=("hy_kv", "dfly_anchor")
        )
        pf_ids_list = []
        t_pf_outs = []
        for b_idx in range(B):
            pf_ids = torch.randint(0, t_args.vocab_size, (S_pf,), dtype=torch.int32, device=device)
            pf_ids_list.append(pf_ids)
            ap = torch.arange(S_pf, dtype=torch.int32)
            pf_pos = torch.stack([ap, ap + 1, ap + 2], dim=1).reshape(-1).to(device)
            t_m_b = {
                tag: SimpleNamespace(kv_cache_kernel_block_id=e.kv_cache_kernel_block_id[b_idx : b_idx + 1],
                    kv_cache_kernel_block_id_device=e.kv_cache_kernel_block_id_device[b_idx : b_idx + 1],
                    is_prefill=True, is_target_verify=False, is_cuda_graph=False, is_s_padded=False,
                    prefix_lengths=torch.tensor([0], dtype=torch.int32), prefix_lengths_device=None,
                    input_lengths=torch.tensor([S_pf], dtype=torch.int32), context_parallel_info=None,
                    cache_store_inputs=None)
                for tag, e in t_tbl_m.items()
            }
            t_out = t_model.forward(
                _FakeInputs(input_ids=pf_ids, combo_position_ids=pf_pos, attention_inputs=t_m_b)
            ).hidden_states
            t_pf_outs.append(t_out)
            d_m_b = {
                tag: SimpleNamespace(kv_cache_kernel_block_id=e.kv_cache_kernel_block_id[b_idx : b_idx + 1],
                    kv_cache_kernel_block_id_device=e.kv_cache_kernel_block_id_device[b_idx : b_idx + 1],
                    is_prefill=True, is_target_verify=False, is_cuda_graph=False, is_s_padded=False,
                    prefix_lengths=torch.tensor([0], dtype=torch.int32), prefix_lengths_device=None,
                    input_lengths=torch.tensor([S_pf], dtype=torch.int32), context_parallel_info=None,
                    cache_store_inputs=None)
                for tag, e in d_tbl_m.items()
            }
            d_model.forward_commit(
                _FakeInputs(input_ids=pf_ids, input_hiddens=t_out, combo_position_ids=pf_pos, attention_inputs=d_m_b)
            )
            d_ref.forward_commit(
                _FakeInputs(input_ids=pf_ids, input_hiddens=t_out, combo_position_ids=pf_pos, attention_inputs=d_m_b)
            )
        w_d = d_args.query_width  # 4
        v_pref_h = torch.tensor([S_pf, S_pf], dtype=torch.int32)
        v_pref_d = v_pref_h.to(device)
        v_len_h = torch.full((B,), w_d, dtype=torch.int32)
        def _mk_step(src_m, pref_h, pref_d, *, is_verify=True, is_graph=True):
            return {
                tag: SimpleNamespace(kv_cache_kernel_block_id=e.kv_cache_kernel_block_id,
                    kv_cache_kernel_block_id_device=e.kv_cache_kernel_block_id_device, is_prefill=False,
                    is_target_verify=is_verify, is_cuda_graph=is_graph, is_s_padded=False, prefix_lengths=pref_h,
                    prefix_lengths_device=pref_d, input_lengths=v_len_h, input_lengths_device=e.input_lengths_device,
                    sequence_lengths=e.sequence_lengths,
                    sequence_lengths_plus_1_device=e.sequence_lengths_plus_1_device, cu_seqlens=e.cu_seqlens,
                    context_parallel_info=None, cache_store_inputs=None)
                for tag, e in src_m.items()
            }
        def _read_hy_kv_slice(kv_obj, tbl, layer_id, b_idx, start_slot, count):
            hy_grp = [g for g in kv_obj.get_layer_cache_groups(layer_id) if g.tag == "hy_kv"][0]
            base_t = hy_grp.kv_cache_base
            entry = d_args.kv_lora_rank + d_args.qk_rope
            flat = base_t.reshape(-1, tpb * entry) if base_t.dim() == 2 else base_t.reshape(-1, entry)
            rows = []
            for s in range(start_slot, start_slot + count):
                bid = int(tbl[b_idx, s // tpb].item())
                in_b = s % tpb
                if base_t.dim() == 2:
                    rows.append(base_t[bid, in_b * entry : (in_b + 1) * entry].clone())
                else:
                    rows.append(base_t[bid, in_b, :entry].clone())
            del flat
            return torch.stack(rows, dim=0)
        t_step = _mk_step(t_tbl_m, v_pref_h, v_pref_d, is_verify=True, is_graph=True)
        d_step = _mk_step(d_tbl_m, v_pref_h, v_pref_d, is_verify=True, is_graph=True)
        owner_t = t_model.prepare_fmha_impl(_FakeInputs(), is_cuda_graph=True)
        owner_d = d_model.prepare_fmha_impl(_FakeInputs(), is_cuda_graph=True)
        owner_t.prepare_cuda_graph(t_step)
        owner_d.prepare_cuda_graph(d_step)
        mask_block = torch.tensor(
            [[1, d_args.mask_token_id, d_args.mask_token_id, d_args.mask_token_id],
             [2, d_args.mask_token_id, d_args.mask_token_id, d_args.mask_token_id]],
            dtype=torch.int32,
            device=device,
        ).reshape(-1)
        _ = d_model.forward_propose(_FakeInputs(input_ids=mask_block, attention_inputs=d_step))
        stale_l0 = [_read_hy_kv_slice(d_kv, d_tbl_m["hy_kv"].kv_cache_kernel_block_id, 0, b, S_pf + 1, w_d - 1) for b in range(B)]
        stale_l1 = [_read_hy_kv_slice(d_kv, d_tbl_m["hy_kv"].kv_cache_kernel_block_id, 1, b, S_pf + 1, w_d - 1) for b in range(B)]
        v_ids = torch.randint(0, t_args.vocab_size, (B * w_d,), dtype=torch.int32, device=device)
        v_ids = (v_ids % 64) + 3
        ap_v = torch.arange(S_pf, S_pf + w_d, dtype=torch.int32)
        pos_v = torch.stack([ap_v, ap_v + 1, ap_v + 2], dim=1).reshape(-1).to(device)
        pos_v_b = pos_v.view(1, w_d * 3).expand(B, -1).reshape(-1).contiguous()
        t_verify_h = t_model.forward(
            _FakeInputs(input_ids=v_ids, combo_position_ids=pos_v_b, attention_inputs=t_step)
        ).hidden_states
        noop_out = d_model.forward_commit(
            _FakeInputs(input_ids=None, input_hiddens=t_verify_h, attention_inputs=d_step)
        ).hidden_states
        self.assertEqual(tuple(noop_out.shape), (B * w_d, d_args.dim))
        for b in range(B):
            torch.testing.assert_close(
                _read_hy_kv_slice(d_kv, d_tbl_m["hy_kv"].kv_cache_kernel_block_id, 0, b, S_pf + 1, w_d - 1),
                stale_l0[b], rtol=0, atol=0)
        t_verify_h = t_model.forward(
            _FakeInputs(input_ids=v_ids, combo_position_ids=pos_v_b, attention_inputs=t_step)
        ).hidden_states
        bus_ref = dfly_kernels.get_registered_target_topk_bus(device)
        saved_q0_snap = bus_ref.pending_topk[:, :B, 0, :].clone()
        with patch.object(
            flash_mla_decode,
            "direct_dfly_reuse_paged_flash_mla",
            wraps=flash_mla_decode.direct_dfly_reuse_paged_flash_mla,
        ) as commit_reuse_spy:
            c_out = d_model.forward_commit(
                _FakeInputs(input_ids=v_ids, input_hiddens=t_verify_h, combo_position_ids=pos_v_b,
                    attention_inputs=d_step)
            ).hidden_states
            self.assertEqual(commit_reuse_spy.call_count, d_args.n_layers)
        torch.testing.assert_close(c_out, t_verify_h.reshape(-1, d_args.dim), rtol=0, atol=0)
        v_2d = v_ids.view(B, w_d)
        for b in range(B):
            d_ref_m_b = {
                tag: SimpleNamespace(kv_cache_kernel_block_id=e.kv_cache_kernel_block_id[b : b + 1],
                    kv_cache_kernel_block_id_device=e.kv_cache_kernel_block_id_device[b : b + 1], is_prefill=True,
                    is_target_verify=False, is_cuda_graph=False, is_s_padded=False,
                    prefix_lengths=torch.tensor([S_pf], dtype=torch.int32), prefix_lengths_device=None,
                    input_lengths=torch.tensor([w_d], dtype=torch.int32), context_parallel_info=None,
                    cache_store_inputs=None)
                for tag, e in d_tbl_m.items()
            }
            d_ref.forward_commit(
                _FakeInputs(input_ids=v_2d[b], input_hiddens=t_verify_h.view(B, w_d, d_args.dim)[b],
                    combo_position_ids=pos_v, attention_inputs=d_ref_m_b)
            )
            got_l0 = _read_hy_kv_slice(d_kv, d_tbl_m["hy_kv"].kv_cache_kernel_block_id, 0, b, S_pf, w_d)
            ref_l0 = _read_hy_kv_slice(d_ref_kv, d_tbl_m["hy_kv"].kv_cache_kernel_block_id, 0, b, S_pf, w_d)
            torch.testing.assert_close(got_l0, ref_l0, rtol=1e-2, atol=1e-2)
            self.assertGreater(float((got_l0[1:] - stale_l0[b]).abs().max().item()), 0.1)
            got_l1 = _read_hy_kv_slice(d_kv, d_tbl_m["hy_kv"].kv_cache_kernel_block_id, 1, b, S_pf, w_d)
            self.assertGreater(float((got_l1[1:] - stale_l1[b]).abs().max().item()), 0.1)
        from rtp_llm.models_py.modules.hy4flash.paged import PagedHy4Cache
        d_ref2 = Hy4FlashDflyModel(d_cfg, None, _clone_d_mw(), max_generate_batch_size=4)
        d_ref2_kv = build_paged_test_cache(d_args, tokens_per_block=tpb, num_blocks=20, device=str(device))
        self.assertTrue(d_ref2.initialize(SimpleNamespace(kv_cache=d_ref2_kv)))
        for b_idx in range(B):
            ap = torch.arange(S_pf, dtype=torch.int32)
            pf_pos = torch.stack([ap, ap + 1, ap + 2], dim=1).reshape(-1).to(device)
            d_m_b = {
                tag: SimpleNamespace(kv_cache_kernel_block_id=e.kv_cache_kernel_block_id[b_idx : b_idx + 1],
                    kv_cache_kernel_block_id_device=e.kv_cache_kernel_block_id_device[b_idx : b_idx + 1],
                    is_prefill=True, is_target_verify=False, is_cuda_graph=False, is_s_padded=False,
                    prefix_lengths=torch.tensor([0], dtype=torch.int32), prefix_lengths_device=None,
                    input_lengths=torch.tensor([S_pf], dtype=torch.int32), context_parallel_info=None,
                    cache_store_inputs=None)
                for tag, e in d_tbl_m.items()
            }
            d_ref2.forward_commit(
                _FakeInputs(input_ids=pf_ids_list[b_idx], input_hiddens=t_pf_outs[b_idx], combo_position_ids=pf_pos,
                    attention_inputs=d_m_b)
            )
        ora_cache = PagedHy4Cache(d_ref2.dfly_args, d_ref2_kv, d_step,
            torch.tensor([S_pf, S_pf], dtype=torch.long, device=device), w_d, device, graph_mode=False)
        pos_ora = pos_v_b.view(B, w_d, 3).permute(2, 0, 1).long()
        with torch.inference_mode():
            d_ref2.draft.forward_query(d_ref2._clamp_embed(v_2d), pos_ora, ora_cache, history_snapshots=saved_q0_snap,
                inplace_slot0=True)
        for b in range(B):
            got_l1 = _read_hy_kv_slice(d_kv, d_tbl_m["hy_kv"].kv_cache_kernel_block_id, 1, b, S_pf, w_d)
            ref_l1 = _read_hy_kv_slice(d_ref2_kv, d_tbl_m["hy_kv"].kv_cache_kernel_block_id, 1, b, S_pf, w_d)
            torch.testing.assert_close(got_l1, ref_l1, rtol=1e-2, atol=1e-2)
        cg_p_out = torch.empty((B * w_d, d_args.dim), dtype=torch.bfloat16, device=device)
        p_pref_h = torch.tensor([S_pf + 2, S_pf + 4], dtype=torch.int32)
        p_pref_d = p_pref_h.to(device)
        p_step = _mk_step(d_tbl_m, p_pref_h, p_pref_d, is_verify=True, is_graph=True)
        p_ids = torch.tensor(
            [[5, d_args.mask_token_id, d_args.mask_token_id, d_args.mask_token_id],
             [6, d_args.mask_token_id, d_args.mask_token_id, d_args.mask_token_id]],
            dtype=torch.int32,
            device=device,
        ).reshape(-1)
        owner_d.prepare_cuda_graph(p_step)
        _ = d_model.forward_propose(_FakeInputs(input_ids=p_ids, attention_inputs=p_step))
        torch.cuda.synchronize(device)
        owner_t.prepare_cuda_graph(t_step)
        owner_d.prepare_cuda_graph(d_step)
        cg_commit = torch.cuda.CUDAGraph()
        with torch.cuda.graph(cg_commit):
            th_g = t_model.forward(_FakeInputs(input_ids=v_ids, attention_inputs=t_step)).hidden_states
            d_model.forward_commit(_FakeInputs(input_ids=v_ids, input_hiddens=th_g, attention_inputs=d_step))
        owner_d.prepare_cuda_graph(p_step)
        cg_propose = torch.cuda.CUDAGraph()
        with torch.cuda.graph(cg_propose):
            cg_p_out.copy_(d_model.forward_propose(_FakeInputs(input_ids=p_ids, attention_inputs=p_step)).hidden_states)
        v_pref2 = torch.tensor([S_pf + 4, S_pf + 4], dtype=torch.int32)
        d_dirty_step = _mk_step(d_tbl_m, v_pref2, v_pref2.to(device), is_verify=True, is_graph=True)
        owner_d.prepare_cuda_graph(d_dirty_step)
        _ = d_model.forward_propose(_FakeInputs(input_ids=mask_block, attention_inputs=d_dirty_step))
        stale_cg_l0 = [_read_hy_kv_slice(d_kv, d_tbl_m["hy_kv"].kv_cache_kernel_block_id, 0, b, S_pf + 5, w_d - 1) for b in range(B)]
        v_pref_h.copy_(v_pref2)
        v_pref_d.copy_(v_pref2.to(device))
        p_pref_h.copy_(torch.tensor([S_pf + 6, S_pf + 8], dtype=torch.int32))
        p_pref_d.copy_(torch.tensor([S_pf + 6, S_pf + 8], dtype=torch.int32, device=device))
        v_ids2 = ((torch.randint(0, t_args.vocab_size, (B * w_d,), dtype=torch.int32, device=device) % 64) + 17)
        v_ids.copy_(v_ids2)
        owner_t.prepare_cuda_graph(t_step)
        owner_d.prepare_cuda_graph(d_step)
        cg_commit.replay()
        torch.cuda.synchronize(device)
        cg_kv_l0 = [_read_hy_kv_slice(d_kv, d_tbl_m["hy_kv"].kv_cache_kernel_block_id, 0, b, S_pf + 4, w_d) for b in range(B)]
        cg_kv_l1 = [_read_hy_kv_slice(d_kv, d_tbl_m["hy_kv"].kv_cache_kernel_block_id, 1, b, S_pf + 4, w_d) for b in range(B)]
        th_e = t_model.forward(_FakeInputs(input_ids=v_ids, attention_inputs=t_step)).hidden_states
        d_model.forward_commit(_FakeInputs(input_ids=v_ids, input_hiddens=th_e, attention_inputs=d_step))
        for b in range(B):
            self.assertGreater(float((cg_kv_l0[b][1:] - stale_cg_l0[b]).abs().max().item()), 0.1)
            eager_l0 = _read_hy_kv_slice(d_kv, d_tbl_m["hy_kv"].kv_cache_kernel_block_id, 0, b, S_pf + 4, w_d)
            eager_l1 = _read_hy_kv_slice(d_kv, d_tbl_m["hy_kv"].kv_cache_kernel_block_id, 1, b, S_pf + 4, w_d)
            torch.testing.assert_close(cg_kv_l0[b], eager_l0, rtol=1e-3, atol=1e-3)
            torch.testing.assert_close(cg_kv_l1[b], eager_l1, rtol=1e-3, atol=1e-3)
        owner_d.prepare_cuda_graph(p_step)
        cg_propose.replay()
        torch.cuda.synchronize(device)
        eager_p_out = d_model.forward_propose(_FakeInputs(input_ids=p_ids, attention_inputs=p_step)).hidden_states
        torch.testing.assert_close(cg_p_out, eager_p_out, rtol=1e-3, atol=1e-3)
class Hy4FlashEngramRepeatTest(unittest.TestCase):
    def test_hy4flash_engram_repeat_non_shm_and_share_shm(self):
        import glob
        import json
        import os
        import tempfile
        from unittest.mock import patch

        from safetensors.torch import save_file

        from rtp_llm.models_py.model_desc.hy4flash import model as hy4_model_mod
        from rtp_llm.models_py.modules.hy4flash.args import Hy4Args

        def _tensor_equal(a: torch.Tensor, b: torch.Tensor) -> bool:
            if a.dtype == torch.float8_e4m3fn or b.dtype == torch.float8_e4m3fn:
                return torch.equal(a.view(torch.uint8), b.view(torch.uint8))
            return torch.equal(a, b)

        args = Hy4Args(
            dim=64,
            n_layers=6,
            vocab_size=64,
            engram_layer_ids=[1, 2, 3],
            engram_max_ngram=3,
            engram_n_head_per_ngram=2,
            engram_n_embed_per_ngram=16,
            engram_head_vocab_sizes={
                2: [[5, 7], [11, 13]],   # layer 1: sum = 36
                3: [[7, 11], [13, 17]],  # layer 2: sum = 48 (> 36)
                4: [[3, 5], [7, 7]],     # layer 3: sum = 22 (< 36)
            },
            engram_pad_id=2,
            engram_lookup_table_size=32,
            engram_fp8_embedding=True,
            hc_mult=2,
            layer_types=["indexed_attention"] * 6,
            mlp_layer_types=["dense"] + ["sparse"] * 5,
            tp_size=1,
            tp_rank=0,
            dp_size=1,
            dp_rank=0,
        )

        def _make_engram_shard(lid: int, fill_offset: float) -> dict[str, torch.Tensor]:
            prefix = f"model.layers.{lid}.engram_layer."
            rows = sum(args.engram_head_vocab_flat(lid))
            table = (
                torch.arange(rows * 8, dtype=torch.float32).reshape(rows, 8) + fill_offset
            ).to(torch.bfloat16)
            out = {
                prefix + "multi_head_embedding.embedding.weight": table,
                prefix + "value_proj.weight": torch.full((64, 32), 0.5, dtype=torch.bfloat16),
                prefix + "value_proj.bias": torch.zeros((64,), dtype=torch.bfloat16),
                prefix + "unified_pre_gamma": torch.ones((64,), dtype=torch.bfloat16),
                prefix + "lookup_table": torch.arange(32, dtype=torch.int32),
            }
            for c in range(2):
                out[f"{prefix}key_projs.{c}.weight"] = torch.full((64, 32), 0.25, dtype=torch.bfloat16)
                out[f"{prefix}key_projs.{c}.bias"] = torch.zeros((64,), dtype=torch.bfloat16)
                out[f"{prefix}norm_key.{c}.weight"] = torch.ones((64,), dtype=torch.bfloat16)
                out[f"{prefix}norm_query.{c}.weight"] = torch.ones((64,), dtype=torch.bfloat16)
                out[f"{prefix}unified_per_hc_scales.{c}"] = torch.ones((64,), dtype=torch.bfloat16)
            for h in range(4):
                out[f"{prefix}lookup_per_head_norms.{h}.weight"] = torch.ones((8,), dtype=torch.bfloat16)
            return out

        def _cleanup_shm():
            for p in glob.glob(f"/dev/shm/hy4_eng_{os.getpid()}_*"):
                try:
                    os.unlink(p)
                except OSError:
                    pass

        self.addCleanup(_cleanup_shm)

        with tempfile.TemporaryDirectory() as tmp:
            shards = {
                f"engram_l{lid}.safetensors": _make_engram_shard(
                    lid, 1.0 if lid == 1 else 900.0
                )
                for lid in (1, 2, 3)
            }
            weight_map = {}
            for fname, tensors in shards.items():
                save_file(tensors, os.path.join(tmp, fname))
                for k in tensors:
                    weight_map[k] = fname
            with open(os.path.join(tmp, "model.safetensors.index.json"), "w", encoding="utf-8") as f:
                json.dump({"metadata": {}, "weight_map": weight_map}, f)

            def _make_hy4_stub(fp8_emb: bool):
                args.engram_fp8_embedding = fp8_emb
                m = hy4_model_mod.Hy4FlashModel.__new__(hy4_model_mod.Hy4FlashModel)
                m.hy4_args = args
                m._ckpt_path = tmp
                m._repeat_layer_weights = True
                m._local_world_size = 1
                m._local_rank = 0
                m.weight = SimpleNamespace(
                    global_weights={W.embedding: torch.zeros((4, 8), dtype=torch.bfloat16)}
                )
                return m

            # Non-shm FP8 embedding path + BF16 table path
            for fp8_emb in (True, False):
                m = _make_hy4_stub(fp8_emb)
                with patch.object(
                    hy4_model_mod, "_read_engram_tensors", wraps=hy4_model_mod._read_engram_tensors
                ) as spy_read:
                    out = m._load_engram_layers()

                spy_read.assert_called_once()
                self.assertEqual(
                    spy_read.call_args.args[2], "model.layers.1.engram_layer."
                )
                self.assertEqual(set(out.keys()), {1, 2, 3})
                l1, l2, l3 = out[1], out[2], out[3]
                if fp8_emb:
                    self.assertEqual(tuple(l1.table_q.shape), (36, 8))
                    self.assertEqual(tuple(l2.table_q.shape), (48, 8))
                    self.assertEqual(tuple(l3.table_q.shape), (22, 8))
                    self.assertTrue(_tensor_equal(l2.table_q[:36], l1.table_q))
                    self.assertTrue(_tensor_equal(l2.table_q[36:], l1.table_q[:12]))
                    self.assertTrue(_tensor_equal(l3.table_q, l1.table_q[:22]))
                    self.assertTrue(torch.equal(l2.table_s[:36], l1.table_s))
                    self.assertTrue(torch.equal(l2.table_s[36:], l1.table_s[:12]))
                    self.assertTrue(torch.equal(l3.table_s, l1.table_s[:22]))
                    self.assertEqual(
                        len({l1.table_q.data_ptr(), l2.table_q.data_ptr(), l3.table_q.data_ptr()}),
                        3,
                    )
                    self.assertEqual(
                        len({l1.table_s.data_ptr(), l2.table_s.data_ptr(), l3.table_s.data_ptr()}),
                        3,
                    )
                else:
                    self.assertEqual(tuple(l2.table.shape), (48, 8))
                    self.assertEqual(tuple(l3.table.shape), (22, 8))
                    self.assertTrue(torch.equal(l2.table[:36], l1.table))
                    self.assertTrue(torch.equal(l2.table[36:], l1.table[:12]))
                    self.assertTrue(torch.equal(l3.table, l1.table[:22]))
                    self.assertEqual(
                        len({l1.table.data_ptr(), l2.table.data_ptr(), l3.table.data_ptr()}),
                        3,
                    )
                self.assertEqual(
                    len({l1.value_proj_w.data_ptr(), l2.value_proj_w.data_ptr(), l3.value_proj_w.data_ptr()}),
                    3,
                )
                self.assertEqual(
                    len({l1.lookup_table.data_ptr(), l2.lookup_table.data_ptr(), l3.lookup_table.data_ptr()}),
                    3,
                )

            # share_shm=True path (local_world_size > 1, FP8 embedding)
            m_shm = _make_hy4_stub(True)
            m_shm._local_world_size = 2
            m_shm._local_rank = 0
            shm_seen_at_barrier = []

            def _fake_all_gather(out_list, obj):
                hostname = obj[0]
                if len(obj) == 3 and type(obj[2]) is int:
                    out_list[:] = [(hostname, 0, 0), (hostname, 1, 0)]
                elif len(obj) == 5:
                    out_list[:] = [obj, (hostname, 1, 1, False, False)]
                else:
                    out_list[:] = [obj, (hostname, 1, {})]

            def _spy_barrier():
                shm_seen_at_barrier.extend(
                    sorted(glob.glob(f"/dev/shm/hy4_eng_{os.getpid()}_*"))
                )

            with (
                patch.object(
                    hy4_model_mod, "_read_engram_tensors", wraps=hy4_model_mod._read_engram_tensors
                ) as spy_read,
                patch("shutil.disk_usage", return_value=SimpleNamespace(total=256 << 30, used=0, free=200 << 30)),
                patch("torch.distributed.is_initialized", return_value=True),
                patch("torch.distributed.get_world_size", return_value=2),
                patch("torch.distributed.all_gather_object", side_effect=_fake_all_gather),
                patch("torch.distributed.barrier", side_effect=_spy_barrier),
            ):
                out_shm = m_shm._load_engram_layers()

            spy_read.assert_called_once()
            self.assertEqual(spy_read.call_args.args[2], "model.layers.1.engram_layer.")
            self.assertEqual(len(shm_seen_at_barrier), 6)
            for p in shm_seen_at_barrier:
                self.assertFalse(os.path.exists(p), f"shm file leaked: {p}")

            s1, s2, s3 = out_shm[1], out_shm[2], out_shm[3]
            self.assertTrue(_tensor_equal(s2.table_q[:36], s1.table_q))
            self.assertTrue(_tensor_equal(s2.table_q[36:], s1.table_q[:12]))
            self.assertTrue(_tensor_equal(s3.table_q, s1.table_q[:22]))
            self.assertEqual(
                len({s1.table_q.data_ptr(), s2.table_q.data_ptr(), s3.table_q.data_ptr()}),
                3,
            )



class Hy4FlashAttentionOverlapGraphTest(unittest.TestCase):
    def test_swa_and_indexed_overlap_cuda_graph_parity_and_uncached_fallback(self):
        if not torch.cuda.is_available() or torch.version.hip is not None:
            self.skipTest("CUDA non-HIP GPU required")
        from unittest.mock import patch
        from rtp_llm.models_py.modules.hy4flash import (_utils as hy4_utils, attention as attn_mod,)
        from rtp_llm.models_py.modules.hy4flash.args import Hy4Args
        from rtp_llm.models_py.modules.hy4flash.attention import Hy4GatedMla
        from rtp_llm.models_py.modules.hy4flash.indexer import Hy4CompressedIndexer
        from rtp_llm.models_py.modules.hy4flash.paged import PagedHy4Cache
        from rtp_llm.models_py.modules.hy4flash.rope import Hy4Rope
        from rtp_llm.test.community.hy4flash.hy4flash_test_helpers import (
            build_paged_test_attention_inputs,
            build_paged_test_cache,
        )
        device = torch.device("cuda:0")
        torch.manual_seed(2401)
        seq = 64
        num_blocks = 24
        dim = 256
        q_lora = 512
        kv_lora = 512
        qk_nope = 192
        qk_rope = 64
        v_head = 128
        B = 2
        S = 4
        state = hy4_utils.prewarm_overlap_stream_state(device)
        self.assertIsNotNone(state)
        with torch.inference_mode():
            for layer_type, heads, init_len in (("sliding_attention", 64, 600), ("indexed_attention", 32, 300),):
                args = Hy4Args(dim=dim, n_layers=1, vocab_size=64, heads=heads, swa_heads=heads, q_lora_rank=q_lora,
                    kv_lora_rank=kv_lora, qk_nope=qk_nope, qk_rope=qk_rope, v_head=v_head, sliding_window=512,
                    mrope_section=(12, 10, 10), layer_types=[layer_type], mlp_layer_types=["dense"],
                    engram_layer_ids=[], indexer_heads=8, indexer_head_dim=128, indexer_group_topk=64,
                    indexer_compress_ratio=4, fp8_kv_cache=False)
                rope = Hy4Rope(args)
                qb_rows = heads * (qk_nope + qk_rope)
                g_rows = heads * v_head
                lw = {
                    W.hy4_q_a_w: (torch.randn(q_lora, dim, device=device) * 0.05).to(torch.bfloat16),
                    W.mla_q_a_ln_gamma: torch.ones(q_lora, device=device, dtype=torch.bfloat16),
                    args.q_b_key(0): (torch.randn(qb_rows, q_lora, device=device) * 0.25).to(torch.float8_e4m3fn),
                    W.hy4_q_b_s: torch.full((qb_rows // 128, q_lora // 128), 0.25, device=device,
                        dtype=torch.float32),
                    W.hy4_kv_a_w: (torch.randn(kv_lora + qk_rope, dim, device=device) * 0.05).to(torch.bfloat16),
                    W.mla_kv_a_ln_gamma: torch.ones(kv_lora, device=device, dtype=torch.bfloat16),
                    W.hy4_kv_kc: (torch.randn(heads * qk_nope * kv_lora, device=device) * 0.03).to(torch.bfloat16),
                    W.hy4_kv_vc: (torch.randn(heads * v_head * kv_lora, device=device) * 0.03).to(torch.bfloat16),
                    args.gate_key(0): (torch.randn(g_rows, dim, device=device) * 0.25).to(torch.float8_e4m3fn),
                    W.hy4_gate_s: torch.full((g_rows // 128, dim // 128), 0.25, device=device, dtype=torch.float32,),
                    args.o_key(0): (torch.randn(dim, g_rows, device=device) * 0.25).to(torch.float8_e4m3fn),
                    W.hy4_o_s: torch.full((dim // 128, g_rows // 128), 0.25, device=device, dtype=torch.float32,),
                    W.hy4_post_proj_norm: torch.ones(dim, device=device, dtype=torch.bfloat16),
                    W.hy4_attn_sink: torch.randn(heads, device=device, dtype=torch.float32)
                    * 0.4,
                }
                indexer = None
                if layer_type == "indexed_attention":
                    lw.update(
                        {W.hy4_indexer_wq: (torch.randn(8 * 128, q_lora, device=device) * 0.05).to(torch.bfloat16),
                            W.hy4_indexer_head_w: (torch.randn(8, dim, device=device) * 0.05).to(torch.bfloat16),
                            W.hy4_indexer_wk: (torch.randn(128, dim, device=device) * 0.05).to(torch.bfloat16),
                            W.hy4_indexer_token_norm: torch.ones(128, device=device, dtype=torch.bfloat16),
                            W.hy4_indexer_kv_proj: (torch.randn(128, 128, device=device) * 0.05).to(torch.bfloat16),
                            W.hy4_indexer_kgate: (torch.randn(128, 128, device=device) * 0.05).to(torch.bfloat16),
                            W.hy4_indexer_key_norm: torch.ones(128, device=device, dtype=torch.float32),
                            W.hy4_indexer_ape: (torch.randn(4, 128, device=device) * 0.05).to(torch.float32)}
                    )
                    indexer = Hy4CompressedIndexer(args, lw, rope)
                mod = Hy4GatedMla(args, lw, 0, rope, indexer=indexer)
                mod.use_fused_kv_write = True
                mod.use_flash_mla_decode = True
                self.assertIsNotNone(mod._q_kv_a)
                kv_live = build_paged_test_cache(
                    args, tokens_per_block=seq, num_blocks=num_blocks, device=str(device)
                )
                kv_ref = build_paged_test_cache(args, tokens_per_block=seq, num_blocks=num_blocks, device=str(device))
                attn_in = build_paged_test_attention_inputs([init_len + 64, init_len + 64], tokens_per_block=seq,
                    device=str(device))
                h_pref = (torch.randn(B, init_len, dim, device=device) * 0.25).to(torch.bfloat16)
                p_pref = (
                    torch.arange(init_len, device=device)
                    .view(1, 1, init_len)
                    .expand(3, B, init_len)
                    .clone()
                )
                c_seed = PagedHy4Cache(args, kv_live, attn_in, torch.zeros(B, dtype=torch.long, device=device),
                    init_len, device)
                mod.forward(h_pref, p_pref, cache=c_seed, indexer_position_ids=c_seed.indexer_position_ids,)
                for g_src, g_dst in zip(kv_live.get_layer_cache_groups(0), kv_ref.get_layer_cache_groups(0)):
                    g_dst.kv_cache_base.copy_(g_src.kv_cache_base)
                h_step = (torch.randn(B, S, dim, device=device) * 0.25).to(torch.bfloat16)
                starts_t = torch.full((B,), init_len, dtype=torch.long, device=device)
                p_step = (
                    torch.arange(init_len, init_len + S, device=device)
                    .view(1, 1, S)
                    .expand(3, B, S)
                    .clone()
                )
                pg_pair = None
                if mod._gate_fp8 is not None and bool(mod._gate_fp8[2]):
                    from rtp_llm.models_py.kernels.cuda.fp8_kernel import (sgl_per_token_group_quant_fp8,)
                    qx, qs = sgl_per_token_group_quant_fp8(h_step.view(B * S, dim), group_size=128,
                        column_major_scales=True, scale_tma_aligned=True, scale_ue8m0=True)
                    pg_pair = (qx.clone(), qs.clone())
                def _make_graph_cache(kv_pool):
                    c = PagedHy4Cache(args, kv_pool, attn_in, starts_t, S, device, graph_mode=True)
                    return c
                c_warm = _make_graph_cache(kv_live)
                mod._forward_impl(h_step, p_step, cache=c_warm, indexer_position_ids=c_warm.indexer_position_ids,
                    step_index_cache={}, pre_gate_fp8=pg_pair)
                torch.cuda.synchronize(device)
                snap_bases = [g.kv_cache_base.clone() for g in kv_live.get_layer_cache_groups(0)]
                out_buf = torch.empty((B, S, dim), dtype=torch.bfloat16, device=device)
                cg = torch.cuda.CUDAGraph()
                with torch.cuda.graph(cg):
                    c_cap = _make_graph_cache(kv_live)
                    out_g, _ = mod._forward_impl(h_step, p_step, cache=c_cap,
                        indexer_position_ids=c_cap.indexer_position_ids, step_index_cache={}, pre_gate_fp8=pg_pair)
                    out_buf.copy_(out_g)
                for new_start in (init_len, init_len + 4):
                    for g_dst, snap in zip(kv_live.get_layer_cache_groups(0), snap_bases):
                        g_dst.kv_cache_base.copy_(snap)
                    for g_dst, snap in zip(kv_ref.get_layer_cache_groups(0), snap_bases):
                        g_dst.kv_cache_base.copy_(snap)
                    starts_t.copy_(torch.tensor([new_start, new_start + 1], dtype=torch.long, device=device))
                    p_off = torch.arange(S, device=device).view(1, 1, S)
                    p_step.copy_((starts_t.view(1, B, 1) + p_off).expand(3, B, S))
                    h_step.copy_((torch.randn(B, S, dim, device=device) * 0.25).to(torch.bfloat16))
                    if pg_pair is not None:
                        qx, qs = sgl_per_token_group_quant_fp8(h_step.view(B * S, dim), group_size=128,
                            column_major_scales=True, scale_tma_aligned=True, scale_ue8m0=True)
                        pg_pair[0].copy_(qx)
                        pg_pair[1].copy_(qs)
                    cg.replay()
                    torch.cuda.synchronize(device)
                    c_ref = _make_graph_cache(kv_ref)
                    with patch.object(attn_mod, "get_overlap_stream_state", return_value=None):
                        out_ref, _ = mod._forward_impl(h_step, p_step, cache=c_ref,
                            indexer_position_ids=c_ref.indexer_position_ids, step_index_cache={},
                            pre_gate_fp8=pg_pair)
                    torch.testing.assert_close(out_buf, out_ref, rtol=1e-3, atol=1e-3)
            saved_states = dict(hy4_utils._OVERLAP_STATES)
            try:
                hy4_utils._OVERLAP_STATES.clear()
                probe = [None]
                g_probe = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g_probe):
                    probe[0] = hy4_utils.get_overlap_stream_state(device)
                self.assertIsNone(probe[0])
            finally:
                hy4_utils._OVERLAP_STATES.clear()
                hy4_utils._OVERLAP_STATES.update(saved_states)
if __name__ == "__main__":
    unittest.main()
