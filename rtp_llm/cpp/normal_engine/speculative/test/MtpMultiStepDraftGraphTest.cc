#include <algorithm>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include <pybind11/embed.h>
#include <pybind11/stl.h>
#include <torch/extension.h>
#include "torch/all.h"
#include "gtest/gtest.h"

#include "rtp_llm/cpp/cache/CacheConfigCreator.h"
#include "rtp_llm/cpp/cache/KVCacheManager.h"
#include "rtp_llm/cpp/cache/test/CacheConfigTestUtils.h"
#include "rtp_llm/cpp/cache/test/TestLayoutSpec.h"
#include "rtp_llm/cpp/config/ConfigModules.h"
#include "rtp_llm/cpp/engine_base/ProposeModelEngineInitParams.h"
#include "rtp_llm/cpp/models/ModelTypes.h"
#include "rtp_llm/cpp/normal_engine/test/MockEngine.h"
#include "rtp_llm/cpp/testing/TestBase.h"
#include "rtp_llm/models_py/bindings/LinearReplay.h"
#include "rtp_llm/models_py/bindings/OpDefs.h"
#include "rtp_llm/models_py/bindings/core/ExecOps.h"

#define private public
#include "rtp_llm/cpp/models/PyWrappedModel.h"
#include "rtp_llm/cpp/normal_engine/speculative/MtpDevicePrepareKernels.h"
#include "rtp_llm/cpp/normal_engine/speculative/MtpExecutor.h"
#include "rtp_llm/cpp/normal_engine/speculative/SpeculativeSampler.h"
#undef private

namespace py = pybind11;
namespace rtp_llm {
namespace {

void ensureRuntimeInitOnce() {
    static std::once_flag once;
    std::call_once(once, []() { if (!isRuntimeInitialized()) initRuntime(0); });
}

class MtpMultiStepDraftGraphTest: public DeviceTestBase {
protected:
    static void SetUpTestSuite() {
        interpreter_ = std::make_unique<py::scoped_interpreter>();
        py::exec(R"(
import importlib.util, os, sys, types
sys.path = [p for p in sys.path if not os.path.isdir(os.path.join(p, "nvidia"))]
sys.modules['_hashlib'] = None
test_srcdir, test_workspace = os.environ.get("TEST_SRCDIR", ""), os.environ.get("TEST_WORKSPACE", "")
runfiles_root = os.path.join(test_srcdir, test_workspace) if (test_srcdir and test_workspace) else ""
if runfiles_root and os.path.isdir(runfiles_root) and runfiles_root not in sys.path:
    sys.path.insert(0, runfiles_root)
import torch
ops_so = os.path.join(runfiles_root, "librtp_compute_ops.so") if runfiles_root else ""
spec = importlib.util.spec_from_file_location("librtp_compute_ops", ops_so)
_ops = importlib.util.module_from_spec(spec)
sys.modules["librtp_compute_ops"] = _ops
spec.loader.exec_module(_ops)
rtp_llm_pkg = sys.modules.get("rtp_llm") or types.ModuleType("rtp_llm")
if runfiles_root:
    rtp_llm_pkg.__path__ = [os.path.join(runfiles_root, "rtp_llm")]
sys.modules["rtp_llm"] = rtp_llm_pkg
ops_pkg = types.ModuleType("rtp_llm.ops"); ops_pkg.compute_ops = _ops
sys.modules["rtp_llm.ops"] = ops_pkg; sys.modules["rtp_llm.ops.compute_ops"] = _ops
models_py = types.ModuleType("rtp_llm.models_py")
models_py.__path__ = [os.path.join(runfiles_root, "rtp_llm", "models_py")] if runfiles_root else []
distributed = types.ModuleType("rtp_llm.models_py.distributed")
distributed.__path__ = [os.path.join(runfiles_root, "rtp_llm", "models_py", "distributed")] if runfiles_root else []
collectives = types.ModuleType("rtp_llm.models_py.distributed.all_reduce")
collectives.begin_graph_capture = collectives.end_graph_capture = collectives.abort_graph_capture = lambda: None
rocm_rccl = types.ModuleType("rtp_llm.models_py.distributed.rocm_rccl")
rocm_rccl.set_graph_capture_nccl_comm = rocm_rccl.enter_graph_capture_mode = lambda *_a: None
rocm_rccl.exit_graph_capture_mode = rocm_rccl.finish_hipgraph_capture_session = lambda: None
collective_torch = types.ModuleType("rtp_llm.models_py.distributed.collective_torch")
collective_torch.Group = types.SimpleNamespace(STAGE=0, TP=1)
collective_torch.barrier = lambda *_a: None
models_py.distributed = distributed; distributed.all_reduce = collectives
distributed.rocm_rccl = rocm_rccl; distributed.collective_torch = collective_torch
sys.modules["rtp_llm.models_py"] = models_py; sys.modules["rtp_llm.models_py.distributed"] = distributed
sys.modules["rtp_llm.models_py.distributed.all_reduce"] = collectives
sys.modules["rtp_llm.models_py.distributed.rocm_rccl"] = rocm_rccl
sys.modules["rtp_llm.models_py.distributed.collective_torch"] = collective_torch
from rtp_llm.models_py.modules.base.common.lm_head import LmHeadModule

class _DummyHeadBase:
    lm_head = None
    def clone_for_cuda_graph(self): return self
    def cuda_graph_draft_prefill_uses_request_lanes(self): return True
    def initialize(self, init_resources):
        if init_resources.lm_head_init_params is not None:
            self.lm_head = LmHeadModule.from_init_params(init_resources.lm_head_init_params)
        return True
    def forward_with_head(self, inputs, fmha_impl=None, *, out_logits=None, select_lm_output=False,
                          emit_bf16=None, use_distributed_argmax=False, compute_top1_token=False, apply_d2t=False):
        outputs = self.forward(inputs, fmha_impl)
        if self.lm_head is None: return outputs
        hidden = outputs.hidden_states
        head_in = torch.index_select(hidden, 0, inputs.lm_output_indexes.to(torch.long)) if select_lm_output else hidden
        logits, token_ids, sharded = self.lm_head.forward(
            head_in, out_logits=out_logits, emit_bf16=emit_bf16,
            use_distributed_argmax=use_distributed_argmax, compute_top1_token=compute_top1_token, apply_d2t=apply_d2t)
        outputs.logits = logits
        if select_lm_output: outputs.selected_hidden_states = head_in
        if token_ids is not None: outputs.token_ids = token_ids
        outputs.logits_are_sharded = sharded
        return outputs
    def forward_multi_step_draft(self, inputs, fmha_impl, k_steps, out_tokens, advance_attention_fn,
                                 *, step_logits_buf=None, emit_bf16=None, use_distributed_argmax=False):
        bs, last = int(out_tokens.size(1)), None
        for step in range(k_steps):
            last = self.forward_with_head(inputs, fmha_impl, out_logits=step_logits_buf, select_lm_output=False,
                                          emit_bf16=emit_bf16, use_distributed_argmax=use_distributed_argmax,
                                          compute_top1_token=True, apply_d2t=True)
            flat_tok = last.token_ids.reshape(bs).to(torch.int32).contiguous()
            out_tokens[step].copy_(flat_tok)
            if step + 1 < k_steps:
                inputs.input_ids.copy_(flat_tok); inputs.input_hiddens.copy_(last.hidden_states); advance_attention_fn()
        return _ops.PyModelOutputs(hidden_states=last.hidden_states, token_ids=out_tokens)

class _FusableDraftFmhaImpl:
    requires_host_mirrors, need_rope_kv_cache, write_cache_store_impl = False, True, None
    def __init__(self, seq_lens_plus_1, block_tables, is_cuda_graph):
        n = int(seq_lens_plus_1.numel())
        self._cg = types.SimpleNamespace(seq_lens=(seq_lens_plus_1.clone() if is_cuda_graph else seq_lens_plus_1), kv_cache_offset=None, N=n)
        self._rope_seq_lens_buf = torch.clamp(seq_lens_plus_1 - 1, min=0)
        self.rope_params = types.SimpleNamespace(sequence_lengths=self._rope_seq_lens_buf)
        self.fmha_params = types.SimpleNamespace(block_tables=block_tables)
    def _get_fusable_rope_seq_lens_buffer(self): return self._rope_seq_lens_buf
    def direct_graph_replay_spec(self, attn_inputs=None, *, is_draft_extend=False, position_id_len_factor=0):
        return _ops.PyDirectGraphReplaySpec(is_decode=True, cg_n=self._cg.N, fmha_seq_lens=self._cg.seq_lens, rope_seq_lens=self._rope_seq_lens_buf)
    def prepare_cuda_graph(self, attn_inputs):
        src = attn_inputs.sequence_lengths_plus_1_device
        self._cg.seq_lens.copy_(src); self._rope_seq_lens_buf.copy_(torch.clamp(src - 1, min=0))

class _PrefillStubFmhaImpl:
    requires_host_mirrors = True
    def prepare_cuda_graph(self, attn_inputs): pass

class StatefulDraftDummyModel(_DummyHeadBase):
    def __init__(self, hidden_size, position_id_len_factor=0):
        self.hidden_size, self.position_id_len_factor = hidden_size, position_id_len_factor
    def prepare_fmha_impl(self, inputs, is_cuda_graph=False):
        if inputs.attention_inputs.is_prefill: return _PrefillStubFmhaImpl()
        return _FusableDraftFmhaImpl(inputs.attention_inputs.sequence_lengths_plus_1_device, inputs.attention_inputs.kv_cache_kernel_block_id_device, is_cuda_graph)
    def forward(self, inputs, fmha_impl=None):
        token_ids = inputs.input_ids; rows = token_ids.numel()
        col_ramp = (torch.arange(self.hidden_size, device=token_ids.device, dtype=torch.float32) * 0.17 + 0.31).unsqueeze(0).expand(rows, self.hidden_size)
        out = torch.sin(col_ramp + token_ids.to(torch.float32).unsqueeze(1) * 0.73)
        if inputs.input_hiddens is not None and inputs.input_hiddens.numel() > 0:
            h = inputs.input_hiddens[:rows].float()
            out = out + 0.45 * h + 0.25 * torch.tanh(torch.roll(h, shifts=1, dims=-1))
        if isinstance(fmha_impl, _FusableDraftFmhaImpl):
            seq_p1 = fmha_impl._cg.seq_lens[:rows].to(torch.float32).unsqueeze(1)
            rope_sl = fmha_impl._rope_seq_lens_buf[:rows].to(torch.float32).unsqueeze(1)
            bt_col0 = fmha_impl.fmha_params.block_tables[:rows, :1].to(torch.float32)
            out = out + 0.11 * torch.cos(col_ramp + seq_p1 * 0.41 + rope_sl * 0.29 + bt_col0 * 0.13)
        if self.position_id_len_factor > 0 and inputs.combo_position_ids is not None and inputs.combo_position_ids.numel() > 0:
            pos = inputs.combo_position_ids[: rows * self.position_id_len_factor].view(rows, self.position_id_len_factor).float()
            out = out + 0.09 * torch.sin(col_ramp[:, :1] + pos[:, :1] * 0.53)
        return _ops.PyModelOutputs(out.to(torch.bfloat16))

class _MultiTokenFmhaImpl:
    requires_host_mirrors, need_rope_kv_cache, write_cache_store_impl = False, True, None
    def __init__(self, attn_inputs, is_cuda_graph, is_prefill):
        self.is_cuda_graph, self.is_prefill = is_cuda_graph, is_prefill
        seq_src = (attn_inputs.prefix_lengths_device + attn_inputs.input_lengths_device) if (is_prefill and attn_inputs.input_lengths_device is not None) else (attn_inputs.prefix_lengths_device if is_prefill else attn_inputs.sequence_lengths_plus_1_device)
        self._cg = types.SimpleNamespace(seq_lens=(seq_src.clone() if is_cuda_graph else seq_src), kv_cache_offset=None, N=int(seq_src.numel()))
        rope_src = attn_inputs.prefix_lengths_device if is_prefill else torch.clamp(attn_inputs.sequence_lengths_plus_1_device - 1, min=0)
        self._rope_seq_lens_buf = rope_src.clone() if is_cuda_graph else rope_src
        self.rope_params = types.SimpleNamespace(sequence_lengths=self._rope_seq_lens_buf, prefix_lengths_device=attn_inputs.prefix_lengths_device, cu_seqlens=attn_inputs.cu_seqlens_device, cu_kv_seqlens=attn_inputs.cu_kv_seqlens_device)
        self.fmha_params = types.SimpleNamespace(block_tables=attn_inputs.kv_cache_kernel_block_id_device)
    def direct_graph_replay_spec(self, attn_inputs=None, *, is_draft_extend=False, position_id_len_factor=0):
        return _ops.PyDirectGraphReplaySpec(is_decode=False, cg_n=self._cg.N, fmha_seq_lens=self._cg.seq_lens, rope_seq_lens=self._rope_seq_lens_buf, kv_cache_offset=None, fmha_block_tables=self.fmha_params.block_tables)
    def prepare_cuda_graph(self, attn_inputs):
        seq_src = (attn_inputs.prefix_lengths_device + attn_inputs.input_lengths_device) if (self.is_prefill and attn_inputs.input_lengths_device is not None) else (attn_inputs.prefix_lengths_device if self.is_prefill else attn_inputs.sequence_lengths_plus_1_device)
        self._cg.seq_lens.copy_(seq_src)
        self._rope_seq_lens_buf.copy_(attn_inputs.prefix_lengths_device if self.is_prefill else torch.clamp(attn_inputs.sequence_lengths_plus_1_device - 1, min=0))

class _DeviceOnlyFmhaImpl(_MultiTokenFmhaImpl):
    def _get_fusable_rope_seq_lens_buffer(self): return self._rope_seq_lens_buf
    def direct_graph_replay_spec(self, attn_inputs=None, *, is_draft_extend=False, position_id_len_factor=0):
        return _ops.PyDirectGraphReplaySpec(is_decode=True, cg_n=self._cg.N, fmha_seq_lens=self._cg.seq_lens, rope_seq_lens=self._rope_seq_lens_buf, kv_cache_offset=None, fmha_block_tables=self.fmha_params.block_tables)

def _expand_req_vec(vec, impl, rows):
    n_seq = int(vec.numel())
    if n_seq <= 0 or rows < n_seq: return None
    if rows == n_seq: return vec
    if not impl.is_cuda_graph and impl.rope_params.cu_seqlens is not None and int(impl.rope_params.cu_seqlens.numel()) >= n_seq + 1:
        lens = (impl.rope_params.cu_seqlens[1 : n_seq + 1] - impl.rope_params.cu_seqlens[:n_seq]).clamp(min=0).to(torch.int64)
        if int(lens.sum().item()) == rows: return vec.repeat_interleave(lens, output_size=rows)
    return vec.repeat_interleave(rows // n_seq)

class DeterministicTargetDummyModel(_DummyHeadBase):
    def __init__(self, hidden_size, lm_head_weight, target_vocab_size):
        self.hidden_size, self.target_vocab_size, self.saw_linear_replay = hidden_size, target_vocab_size, False
        rows = lm_head_weight[:target_vocab_size].float()
        self.dir_bank = (rows / rows.norm(dim=-1, keepdim=True).clamp(min=1e-4)).to(lm_head_weight.dtype)
    def prepare_fmha_impl(self, inputs, is_cuda_graph=False):
        return {tag: _MultiTokenFmhaImpl(ai, is_cuda_graph, ai.is_prefill) for tag, ai in inputs.attention_inputs.items()} if isinstance(inputs.attention_inputs, dict) else _MultiTokenFmhaImpl(inputs.attention_inputs, is_cuda_graph, inputs.attention_inputs.is_prefill)
    def forward(self, inputs, fmha_impl=None):
        token_ids = inputs.input_ids; rows = token_ids.numel()
        target_next = torch.where(token_ids < 12, (token_ids + 1) % self.target_vocab_size, torch.where(token_ids == 12, torch.full_like(token_ids, 20), (token_ids * 3 + 5) % self.target_vocab_size))
        out = self.dir_bank.index_select(0, target_next.long().clamp(0, self.target_vocab_size - 1)).float() * 4.0
        impl = (fmha_impl.get("full") or next(iter(fmha_impl.values()), None)) if isinstance(fmha_impl, dict) else fmha_impl
        if impl is not None:
            exp_sp = _expand_req_vec(impl._cg.seq_lens, impl, rows)
            if exp_sp is not None: out = out + (exp_sp.float() * 1e-4).unsqueeze(1)
        lr = next((ai.linear_replay for ai in inputs.attention_inputs.values() if ai.linear_replay is not None), None) if isinstance(inputs.attention_inputs, dict) else inputs.attention_inputs.linear_replay
        if lr is not None:
            self.saw_linear_replay = True
            lr_fold = (lr.slot_ids.float() * 3.0 + lr.prev_accept_lengths.float() * 5.0 + lr.history_valid_lengths.float() * 7.0
                       + lr.history_log_banks.float() * 11.0 + lr.init_kinds.float() * 13.0 + lr.anchor_processed_lengths.float() * 17.0)
            for g in range(int(lr.active_block_ids.shape[0])):
                lr_fold = lr_fold + lr.active_block_ids[g].float() * float(19 + 4 * g) + lr.state_read_block_ids[g].float() * float(23 + 4 * g)
            lr_sig = torch.fmod(torch.abs(lr_fold), 13.0) * (lr.slot_ids >= 0).to(torch.float32) * 0.0625
            exp_lr = _expand_req_vec(lr_sig, impl, rows)
            if exp_lr is not None: out = out.clone(); out[:, 0:1] = out[:, 0:1] + exp_lr.unsqueeze(1)
        return _ops.PyModelOutputs(out.to(torch.bfloat16))

class ConfidenceDraftDummyModel(_DummyHeadBase):
    def __init__(self, hidden_size, target_vocab_size, spike_steps=2):
        self.hidden_size, self.target_vocab_size, self.spike_steps, self.saw_linear_replay = hidden_size, target_vocab_size, spike_steps, False
    def prepare_fmha_impl(self, inputs, is_cuda_graph=False):
        b = lambda ai: _MultiTokenFmhaImpl(ai, is_cuda_graph, ai.is_prefill) if (ai.is_prefill or ai.is_target_verify or ai.is_draft_extend) else _DeviceOnlyFmhaImpl(ai, is_cuda_graph, ai.is_prefill)
        return {tag: b(ai) for tag, ai in inputs.attention_inputs.items()} if isinstance(inputs.attention_inputs, dict) else b(inputs.attention_inputs)
    def forward(self, inputs, fmha_impl=None):
        if isinstance(inputs.attention_inputs, dict) and any(ai.linear_replay is not None for ai in inputs.attention_inputs.values()):
            self.saw_linear_replay = True
        elif not isinstance(inputs.attention_inputs, dict) and inputs.attention_inputs.linear_replay is not None:
            self.saw_linear_replay = True
        token_ids = inputs.input_ids; rows = token_ids.numel()
        col_ramp = (torch.arange(self.hidden_size, device=token_ids.device, dtype=torch.float32) * 0.13 + 0.25).unsqueeze(0).expand(rows, self.hidden_size)
        out = torch.sin(col_ramp + token_ids.to(torch.float32).unsqueeze(1) * 0.47) * 0.25
        if inputs.input_hiddens is not None and inputs.input_hiddens.numel() > 0:
            out = out + 0.35 * inputs.input_hiddens[:rows].float()
        impl = (fmha_impl.get("full") or next(iter(fmha_impl.values()), None)) if isinstance(fmha_impl, dict) else fmha_impl
        if impl is not None:
            seq_src = impl.rope_params.prefix_lengths_device if (impl.is_prefill and impl.rope_params.prefix_lengths_device.numel() > 0) else impl._cg.seq_lens
            exp_seq = _expand_req_vec(seq_src, impl, rows)
            if exp_seq is not None:
                seq_v = exp_seq.float().unsqueeze(1)
                amp = torch.where(seq_v < float(4 + self.spike_steps), 8.0, 0.05)
                out = out * amp + 0.02 * torch.cos(col_ramp + seq_v * 0.19)
        return _ops.PyModelOutputs(out.to(torch.bfloat16))
)");
    }

    static void TearDownTestSuite() { interpreter_.reset(); }

    struct DraftHarness {
        std::shared_ptr<KVCacheManager> cache_manager;
        std::unique_ptr<PyWrappedModel> model;
        py::object                      py_model;
    };

    static CacheConfig makeTestCacheConfig(int tokens_per_block = 32, int test_block_num = 32, int max_seq_len = 64, int propose_step = 12) {
        ModelConfig mc; mc.num_layers = 1; mc.max_seq_len = max_seq_len; mc.data_type = TYPE_INT8;
        mc.attn_config.kv_head_num = 4; mc.attn_config.size_per_head = 64;
        mc.attn_config.tokens_per_block = tokens_per_block; mc.attn_config.kernel_tokens_per_block = tokens_per_block;
        mc.attn_config.kv_cache_dtype = KvCacheDataType::BASE; setDefaultMhaKVCacheSpecDescs(mc);
        KVCacheConfig kv; kv.test_block_num = test_block_num; kv.seq_size_per_block = tokens_per_block; kv.kernel_seq_size_per_block = tokens_per_block;
        SpeculativeExecutionConfig sp; sp.type = SP_TYPE_MTP; sp.gen_num_per_cycle = propose_step;
        ParallelismConfig pc;
        auto cfg = CacheConfigCreator::createConfig(mc, pc, kv, sp, &mc, true, false);
        cfg.finalizeBlockNums(CacheConfigCreator::computeLocalBlockNum(cfg, mc, RuntimeConfig{}, kv, pc, std::nullopt, sp), RuntimeConfig{});
        return cfg;
    }

    DraftHarness buildDraftModelHarness(int hidden_size, int, int, const torch::Tensor& lm_head_bf16, const torch::Tensor& d2t_map,
                                        const std::vector<int>& decode_bs_buckets, int propose_step, int position_id_len_factor = 0,
                                        const std::vector<int>& multi_step_draft_k_steps = {}) {
        ensureRuntimeInitOnce();
        const auto cache_cfg = makeTestCacheConfig(32, 32, 64, propose_step);
        auto manager = std::make_shared<KVCacheManager>(cache_cfg); RTP_LLM_CHECK_WITH_INFO(manager->init(), "KVCacheManager init failed");
        Weights w; w.layers.resize(1); auto lm = std::make_shared<DenseWeights>(); lm->kernel = lm_head_bf16; w.lm_head = std::move(lm); w.d2t_map = d2t_map;
        GptModelDescription desc; desc.data_type = DataType::TYPE_BF16; desc.norm_type = NormType::rmsnorm;
        desc.attention_conf.head_num = 4; desc.attention_conf.kv_head_num = 4; desc.attention_conf.size_per_head = 64;
        desc.attention_conf.rope_config.style = position_id_len_factor > 0 ? RopeStyle::Mrope : RopeStyle::Base;
        desc.attention_conf.rope_config.index_factor = position_id_len_factor;
        HWKernelConfig hw; hw.enable_cuda_graph = true; hw.decode_capture_batch_sizes = decode_bs_buckets;
        SpeculativeExecutionConfig sp; sp.type = SP_TYPE_MTP; sp.gen_num_per_cycle = propose_step;
        ConcurrencyConfig cc; cc.concurrency_limit = decode_bs_buckets.empty() ? 8 : decode_bs_buckets.back();
        RuntimeConfig rc; rc.max_generate_batch_size = cc.concurrency_limit;
        GptModelInitParams params{std::move(w), std::move(desc), manager->getMTPModuleGroupedCacheLayerLayout(0), 1, ParallelismConfig{},
                                  std::move(hw), ProfilingDebugLoggingConfig{}, std::move(rc), std::move(cc), std::move(sp),
                                  64, hidden_size, manager, std::make_optional(0)};
        params.kernel_block_table_width = 2; params.multi_step_draft_k_steps = multi_step_draft_k_steps;
        py::gil_scoped_acquire gil;
        py::object py_model = py::module_::import("__main__").attr("StatefulDraftDummyModel")(hidden_size, position_id_len_factor);
        return DraftHarness{std::move(manager), std::make_unique<PyWrappedModel>(params, py_model, false, false), std::move(py_model)};
    }

    static GptModelInputs makeDraftDecodeInputs(int bs, const torch::Tensor& tok, const torch::Tensor& hid, const torch::Tensor& seq,
                                                const torch::Tensor& bt, const torch::Tensor& pos = torch::Tensor()) {
        GptModelInputs in; in.combo_tokens = tok; in.input_lengths = torch::ones({bs}, torch::kInt32);
        in.prefix_lengths = torch::empty({0}, torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA));
        in.sequence_lengths = seq; in.last_hidden_states = hid; in.kv_cache_kernel_block_id = bt;
        if (pos.defined()) in.combo_position_ids = pos;
        return in;
    }

    static std::shared_ptr<KVCacheManager> makeHybridCacheManager(int tokens_per_block = 32, int test_block_num = 64) {
        auto linear = test::makeLinearSpec("linear", 4, TYPE_FP16, 1, 1), full = test::makeMhaSpec("full", 4, TYPE_FP16, 1, 4);
        auto cfg = test::makeSingleLayerCacheConfig(linear, CacheGroupType::LINEAR, tokens_per_block); cfg.layer_num = 2;
        cfg.fromGroupedSpecs({linear, full}, {{0}, {1}}, {CacheGroupType::LINEAR, CacheGroupType::FULL}, {"linear", "full"});
        cfg.mtp_sub_configs.push_back(cfg.mergeMTPModule(test::makeSingleLayerCacheConfig(full, CacheGroupType::FULL, tokens_per_block), 0, 2));
        cfg.finalizeBlockNums(test_block_num, RuntimeConfig{});
        cfg.linear_replay = LinearReplayPlan::create({int(cfg.topology().groupIdForTag("linear"))}, 4, 16, {1, 1}, {1, 1}, false, TYPE_FP16, 1);
        auto mgr = std::make_shared<KVCacheManager>(cfg); RTP_LLM_CHECK_WITH_INFO(mgr->init(), "Hybrid KVCacheManager init failed");
        return mgr;
    }

    inline static std::unique_ptr<py::scoped_interpreter> interpreter_;
};

TEST_F(MtpMultiStepDraftGraphTest, FusedMultiStepDraftGraphBitExactAcrossK4K8K12WithD2tAndPos) {
    const auto cuda_i32 = torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA);
    const auto cuda_i64 = torch::TensorOptions().dtype(torch::kInt64).device(torch::kCUDA);
    const auto cuda_bf16 = torch::TensorOptions().dtype(torch::kBFloat16).device(torch::kCUDA);
    constexpr int kHidden = 32, kDraftVocab = 32, kTargetVocab = 248320;
    torch::manual_seed(2026);
    auto lm_head = torch::randn({kDraftVocab, kHidden}, cuda_bf16) * 0.5f;
    std::vector<int64_t> sparse_targets(kDraftVocab);
    for (int i = 0; i < kDraftVocab; ++i) sparse_targets[i] = (int64_t(i) * 7919 + 17) % kTargetVocab;
    auto d2t_sparse = torch::tensor(sparse_targets, cuda_i64);

    for (const bool use_d2t : {false, true}) {
        for (const int pos_factor : {0, 1}) {
            const auto d2t_map = use_d2t ? d2t_sparse : torch::Tensor();
            auto harness = buildDraftModelHarness(kHidden, kDraftVocab, use_d2t ? kTargetVocab : kDraftVocab, lm_head, d2t_map,
                                                  {1, 4, 8}, 12, pos_factor, std::vector<int>{3, 7, 11});
            speculative::FastTopKSampler unfused_sampler(d2t_map, false);
            for (const int bs : {1, 2, 4, 6}) {
                for (const int k_propose : {4, 8, 12}) {
                    const int k_steps = k_propose - 1;
                    ASSERT_TRUE(harness.model->canSkipAsyncPrepare(bs, 1));
                    std::vector<int32_t> init_toks(bs);
                    for (int b = 0; b < bs; ++b) init_toks[b] = use_d2t ? int32_t(sparse_targets[(b * 5 + 3) % kDraftVocab]) : ((b * 5 + 3) % kDraftVocab);
                    auto tok0 = torch::tensor(init_toks, cuda_i32), hid0 = torch::randn({bs, kHidden}, cuda_bf16) * 0.15f;
                    auto seq0 = torch::arange(2, 2 + bs, cuda_i32), bt = torch::zeros({bs, 2}, cuda_i32);
                    for (int b = 0; b < bs; ++b) { bt[b][0] = b + 1; bt[b][1] = b + 9; }
                    torch::Tensor pos0 = pos_factor > 0 ? torch::arange(5, 5 + bs * pos_factor, cuda_i32) : torch::Tensor();
                    std::vector<torch::Tensor> ref_cols;
                    auto step_in = makeDraftDecodeInputs(bs, tok0, hid0, seq0, bt, pos0); step_in.allow_borrowed_graph_outputs = true;
                    for (int step = 0; step < k_steps; ++step) {
                        step_in.allow_decode_continuation = (step > 0);
                        auto out = harness.model->forward(step_in);
                        auto tok_col = unfused_sampler.forward(out.logits, 1).token_ids.reshape({bs}).to(torch::kInt32);
                        ref_cols.push_back(tok_col.clone());
                        if (step + 1 < k_steps) {
                            auto next_seq = torch::empty_like(step_in.sequence_lengths);
                            auto next_pos = step_in.combo_position_ids.defined() ? torch::empty_like(step_in.combo_position_ids) : torch::Tensor();
                            mtp_device_kernels::invokeMtpAdvanceDraftInput(step_in.sequence_lengths, step_in.combo_position_ids, next_seq, next_pos);
                            step_in.combo_tokens = tok_col; step_in.last_hidden_states = out.all_hidden_states;
                            step_in.sequence_lengths = next_seq; if (next_pos.defined()) step_in.combo_position_ids = next_pos;
                        }
                    }
                    auto ref_tokens = torch::stack(ref_cols, 0).contiguous();
                    auto fused_in = makeDraftDecodeInputs(bs, tok0, hid0, seq0, bt, pos0); fused_in.draft_decode_steps = k_steps;
                    auto fused_tokens = harness.model->forward(fused_in).multi_step_token_ids;
                    ASSERT_TRUE(fused_tokens.defined()); torch::cuda::synchronize();
                    ASSERT_EQ(fused_tokens.sizes(), (std::vector<int64_t>{k_steps, bs}));
                    for (int s = 0; s < k_steps; ++s) EXPECT_TRUE(fused_tokens[s].is_contiguous());
                    EXPECT_TRUE(torch::equal(fused_tokens, ref_tokens));
                }
            }
        }
    }
}

TEST_F(MtpMultiStepDraftGraphTest, LinearReplayDirectTargetVerifyReplayParity) {
    ensureRuntimeInitOnce();
    const auto cuda_i32 = torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA);
    const auto cuda_i64 = torch::TensorOptions().dtype(torch::kInt64).device(torch::kCUDA);
    const auto cuda_bf16 = torch::TensorOptions().dtype(torch::kBFloat16).device(torch::kCUDA);
    constexpr int kHidden = 64, kTargetVocab = 48, kDraftVocab = 32, kPropose = 4, kTokensPerBs = kPropose + 1;
    torch::manual_seed(7071);
    auto target_lm_head = torch::randn({kTargetVocab, kHidden}, cuda_bf16) * 0.5f;
    auto draft_lm_head = torch::randn({kDraftVocab, kHidden}, cuda_bf16) * 0.5f;
    auto d2t_map = torch::arange(0, kDraftVocab, cuda_i64).contiguous();

    auto build_hybrid_executor = [&](bool enable_cuda_graph) {
        CustomConfig custom; ModelConfig mc; RuntimeConfig rc; KVCacheConfig kv; custom.tokens_per_block = 32;
        auto params = createEngineInitParams(custom, mc, rc, kv);
        params.model_config_.data_type = DataType::TYPE_BF16; params.model_config_.vocab_size = kTargetVocab;
        params.model_config_.hidden_size = kHidden; params.model_config_.num_layers = 2; params.model_config_.max_seq_len = 64;
        params.model_config_.attn_config.head_num = 4; params.model_config_.attn_config.kv_head_num = 4; params.model_config_.attn_config.size_per_head = 64;
        params.model_config_.attn_config.tokens_per_block = 32; params.model_config_.attn_config.kernel_tokens_per_block = 32;
        params.model_config_.attn_config.rope_config.style = RopeStyle::Base; setDefaultMhaKVCacheSpecDescs(params.model_config_);
        params.sp_config.type = SP_TYPE_MTP; params.sp_config.gen_num_per_cycle = kPropose;
        params.hw_kernel_config.enable_cuda_graph = enable_cuda_graph; params.hw_kernel_config.decode_capture_batch_sizes = {2, 4};
        params.concurrency_config.concurrency_limit = 4; params.runtime_config.max_generate_batch_size = 4;
        params.gpt_weights.layers.resize(2);
        auto th = std::make_shared<DenseWeights>(); th->kernel = target_lm_head; params.gpt_weights.lm_head = std::move(th);
        auto cache_mgr = makeHybridCacheManager(32, 64);
        auto mtp_model_params = std::make_unique<std::vector<std::unique_ptr<EngineInitParams>>>();
        auto mp = std::make_unique<EngineInitParams>(params); mp->model_id = 1; mp->model_config_.num_layers = 1;
        mp->model_config_.vocab_size = kDraftVocab; mp->model_config_.input_vocab_size = kTargetVocab; mp->gpt_weights.layers.resize(1);
        auto dh = std::make_shared<DenseWeights>(); dh->kernel = draft_lm_head; mp->gpt_weights.lm_head = std::move(dh); mp->gpt_weights.d2t_map = d2t_map;
        mtp_model_params->push_back(std::move(mp));
        py::object py_target, py_draft;
        {
            py::gil_scoped_acquire gil; auto mm = py::module_::import("__main__");
            py_target = mm.attr("DeterministicTargetDummyModel")(kHidden, target_lm_head, kTargetVocab);
            py_draft = mm.attr("ConfidenceDraftDummyModel")(kHidden, kTargetVocab, 4);
            params.py_model = py_target; params.py_sp_model = py_draft;
        }
        auto pp = std::make_unique<ProposeModelEngineInitParams>(SP_TYPE_MTP, kPropose, std::move(mtp_model_params));
        return std::tuple{std::make_unique<MtpExecutor>(params, pp, cache_mgr, 2, false), cache_mgr, py_target, py_draft};
    };

    auto [graph_exec, mgr_g, py_target_g, py_draft_g] = build_hybrid_executor(true);
    auto [ref_exec, mgr_r, py_target_r, py_draft_r] = build_hybrid_executor(false);
    auto* target_py = dynamic_cast<PyWrappedModel*>(graph_exec->model_.get());
    auto* draft_py = dynamic_cast<PyWrappedModel*>(graph_exec->sp_prefill_draft_model_ ? graph_exec->sp_prefill_draft_model_.get() : graph_exec->draft_model_.get());
    ASSERT_TRUE(target_py && draft_py && target_py->canSkipAsyncPrepare(1, kTokensPerBs) && target_py->canSkipAsyncPrepare(2, kTokensPerBs) && draft_py->canSkipAsyncPrepare(1, kTokensPerBs));

    auto make_verify_inputs = [&](int bs, const std::vector<int32_t>& toks, const std::vector<int32_t>& slots, const std::vector<int32_t>& prev_acc,
                                  const std::vector<int32_t>& hist, const std::vector<int32_t>& banks, const std::vector<int32_t>& kinds,
                                  const std::vector<int32_t>& anchors, const std::vector<int32_t>& act, const std::vector<int32_t>& rd) {
        GptModelInputs in; in.is_target_verify = true; in.combo_tokens = torch::tensor(toks, cuda_i32);
        in.combo_position_ids = torch::arange(0, bs * kTokensPerBs, cuda_i32) + 4;
        in.input_lengths = torch::full({bs}, kTokensPerBs, torch::kInt32); in.prefix_lengths = torch::full({bs}, 4, cuda_i32);
        in.sequence_lengths = torch::empty({0}, cuda_i32); in.lm_output_indexes = torch::arange(0, bs * kTokensPerBs, torch::kInt32);
        in.kv_cache_group_tags = {"linear", "full"}; auto bt = torch::zeros({2, bs, 2}, cuda_i32);
        for (int b = 0; b < bs; ++b) { bt[0][b][0] = b + 1; bt[1][b][0] = b + 3; }
        in.kv_cache_kernel_block_id = bt; in.kv_cache_block_id = bt;
        auto lr = LinearReplayInputs::allocateInactive(bs, 2, torch::kCUDA);
        lr.slot_ids = torch::tensor(slots, cuda_i32); lr.prev_accept_lengths = torch::tensor(prev_acc, cuda_i32);
        lr.history_valid_lengths = torch::tensor(hist, cuda_i32); lr.history_log_banks = torch::tensor(banks, cuda_i32);
        lr.init_kinds = torch::tensor(kinds, cuda_i32); lr.anchor_processed_lengths = torch::tensor(anchors, cuda_i32);
        lr.active_block_ids[0].copy_(torch::tensor(act, cuda_i32)); lr.state_read_block_ids[0].copy_(torch::tensor(rd, cuda_i32));
        in.linear_replay = std::move(lr); return in;
    };
    auto assert_replay_parity = [&](const GptModelInputs& in, const char* label) {
        auto g_out = target_py->forward(in);
        auto e_out = ref_exec->model_->forward(in);
        torch::cuda::synchronize();
        ASSERT_TRUE(g_out.logits.defined() && e_out.logits.defined() && g_out.hidden_states.defined() && e_out.hidden_states.defined());
        EXPECT_TRUE(torch::equal(g_out.logits, e_out.logits)) << label;
        EXPECT_TRUE(torch::equal(g_out.hidden_states, e_out.hidden_states)) << label;
    };

    assert_replay_parity(make_verify_inputs(2, {1,2,3,4,5,6,7,8,9,10}, {0,1}, {1,3}, {0,5}, {0,1}, {2,0}, {0,7}, {1,2}, {-1,2}), "bs2_initial");
    assert_replay_parity(make_verify_inputs(2, {2,3,4,5,6,4,5,6,7,8}, {2,3}, {4,1}, {5,0}, {1,0}, {0,1}, {11,3}, {3,4}, {1,4}), "bs2_flipped");
    assert_replay_parity(make_verify_inputs(2, {1,2,3,4,5,3,4,5,6,7}, {1,-1}, {2,0}, {5,0}, {1,0}, {0,0}, {9,0}, {5,-1}, {2,-1}), "bs2_mixed");
    {
        auto bad = make_verify_inputs(1, {1,2,3,4,5}, {0}, {1}, {5}, {0}, {0}, {4}, {1}, {1});
        bad.is_target_verify = false; bad.is_draft_extend = true;
        bad.last_hidden_states = torch::zeros({kTokensPerBs, kHidden}, cuda_bf16); bad.lm_output_indexes = torch::tensor({2}, torch::kInt32);
        EXPECT_FALSE(draft_py->checkCommonDirectGraphReplay(bad, false));
    }
    assert_replay_parity(make_verify_inputs(1, {3,4,5,6,7}, {2}, {3}, {5}, {1}, {0}, {12}, {6}, {5}), "bs1_shrunk");

    auto* cg = dynamic_cast<CudaGraphRunner*>(target_py->graph_runner_.get()); ASSERT_NE(cg, nullptr);
    bool verified_tail = false;
    auto read_i32 = [](const int32_t* p, int64_t n) {
        std::vector<int32_t> h(size_t(n), 999);
        EXPECT_EQ(cudaMemcpy(h.data(), p, size_t(n) * 4, cudaMemcpyDeviceToHost), cudaSuccess);
        return h;
    };
    for (const auto& [key, inst] : cg->graph_instances_) {
        (void)key; const auto& c = inst.mem_hold_.direct_multi_token_cache_;
        if (!c.ready || c.captured_bs != 2) continue;
        verified_tail = true; torch::cuda::synchronize();
        EXPECT_EQ(read_i32(c.lr_slot_ids_ptr, 2)[1], -1);
        EXPECT_EQ(read_i32(c.lr_prev_accept_lengths_ptr, 2)[1], 0);
        EXPECT_EQ(read_i32(c.lr_active_block_ids_ptr, 2)[0], 6);
        EXPECT_EQ(read_i32(c.lr_active_block_ids_ptr, 2)[1], -1);
    }
    EXPECT_TRUE(verified_tail);
    { py::gil_scoped_acquire gil; EXPECT_TRUE(py::cast<bool>(py_target_g.attr("saw_linear_replay"))); EXPECT_FALSE(py::cast<bool>(py_draft_g.attr("saw_linear_replay"))); }
}

}  // namespace
}  // namespace rtp_llm
