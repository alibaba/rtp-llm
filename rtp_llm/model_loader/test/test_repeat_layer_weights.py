import json
import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch
from safetensors.torch import load_file, save_file

from rtp_llm.config.py_config_modules import PyEnvConfigs
from rtp_llm.model_loader.attn_weight import MlaAttnAtomicWeight, MlaConfig
from rtp_llm.model_loader.ffn_weight import MoeAtomicWeight, MoeConfig
from rtp_llm.model_loader.load_config import LoadConfig, LoadMethod
from rtp_llm.model_loader.loader import ModelLoader
from rtp_llm.model_loader.model_weight_info import ModelWeightInfo, ModelWeights
from rtp_llm.model_loader.weight_module import AtomicWeight
from rtp_llm.ops import TaskType
from rtp_llm.utils.database import CkptDatabase
from rtp_llm.utils.model_weight import CkptWeightInfo, W, identity, stack_


def _make_stub_device():
    def _shuffle_moe(tensor, compute_dtype, name):
        out = tensor.clone()
        if name == W.moe_w1:
            out.is_shuffled = True
        return out

    return SimpleNamespace(
        support_dio_load=False, get_mem_info=lambda: None, shuffle_moe_weight=_shuffle_moe,
        maybe_rewrite_weight_by_key=lambda _, tensor, **kwargs: tensor,
        maybe_prepare_static_weights_for_fp4_moe=lambda _w, _s, k, s: (k, s),
    )


def _tensor_equal(a: torch.Tensor, b: torch.Tensor) -> bool:
    if a.dtype == torch.float8_e4m3fn or b.dtype == torch.float8_e4m3fn:
        return torch.equal(a.view(torch.uint8), b.view(torch.uint8))
    return torch.equal(a, b)


def _make_fake_autoloader(recorded):
    class _FakeAutoLoader:
        def __init__(self, pg, hf_weights_files, device="cpu", tensor_filter=None, local_copyout_filter=None, stacked_moe_tensors=None):
            recorded["files"] = list(hf_weights_files)
            recorded["stacked_moe_tensors"] = dict(stacked_moe_tensors or {})
            self._files, self._tensor_filter, self._stacked = list(hf_weights_files), tensor_filter, dict(stacked_moe_tensors or {})

        def iterate_weights(self):
            for path in self._files:
                for name, tensor in load_file(path).items():
                    if self._tensor_filter is not None and not self._tensor_filter(name):
                        continue
                    if name in self._stacked:
                        tmpl = self._stacked[name]
                        for eid in range(tensor.shape[0]):
                            yield tmpl.format(expert_id=eid), tensor[eid]
                    else:
                        yield name, tensor

        def close(self):
            return None

    return _FakeAutoLoader


def _build_load_config(database: CkptDatabase, num_layers: int, *, moe_layer_index=None, expert_num: int = 0, phy_exp_num: int = 0, is_ft_style_weight: bool = False) -> LoadConfig:
    return LoadConfig(
        database=database, num_layers=num_layers, hidden_size=8, head_num=4, head_num_kv=4, size_per_head=4,
        moe_pure_tp_mode=False, align_size=1, moe_align_size=1, moe_layer_index=list(moe_layer_index or []),
        moe_n_group=0, expert_num=expert_num, enable_eplb=False, phy_exp_num=phy_exp_num,
        tp_size=1, tp_rank=0, ep_size=1, ep_rank=0, dp_size=1, dp_rank=0,
        lm_head_tp_size=1, lm_head_tp_rank=0, ffn_tp_size=1, ffn_tp_rank=0, num_nodes=1,
        compute_dtype=torch.bfloat16, layer_range=range(num_layers), exported_device=_make_stub_device(),
        phy2log=None, repeat_layer_weights=True, is_ft_style_weight=is_ft_style_weight,
    )


def _build_loader(database: CkptDatabase, model_weight_info: ModelWeightInfo, load_config: LoadConfig) -> ModelLoader:
    mc = SimpleNamespace(
        task_type=TaskType.LANGUAGE_MODEL, compute_dtype=load_config.compute_dtype, num_layers=load_config.num_layers,
        expert_num=load_config.expert_num, moe_layer_index=load_config.moe_layer_index,
        _extra_weight_bytes=0.0, _replicated_extra_weight_bytes=0.0,
        eval_model_weight_size_parts=lambda *_: (1024.0, 1024.0), phy2log_path=None, ckpt_path="",
        vocab_size=16, normalize_lm_head_weight=False, logit_scale=1.0, quant_algo=None,
    )
    wi = MagicMock(
        is_attn_model=False, layer_range=load_config.layer_range, expert_num_=load_config.expert_num,
        phy_exp_num_=load_config.phy_exp_num, ep_size=1, num_nodes=1, moe_layer_index_=load_config.moe_layer_index,
        moe_style_=1 if load_config.moe_layer_index else 0, enable_eplb_=False, _quant_config=None, model_config=mc,
    )
    wi.create_model_weight_info.return_value = model_weight_info
    wi.create_load_config.side_effect = lambda **kw: load_config.model_copy(update={
        "repeat_layer_weights": (
            kw["repeat_layer_weights"]
            if "repeat_layer_weights" in kw
            else load_config.repeat_layer_weights
        ),
        "exported_device": (
            kw["exported_device"]
            if "exported_device" in kw
            else load_config.exported_device
        ),
    })
    with patch.object(ModelLoader, "_create_expert_placement", return_value=None), patch(
        "rtp_llm.device.get_current_device", return_value=load_config.exported_device
    ):
        return ModelLoader(mc, wi, [], database, load_method=LoadMethod.FASTSAFETENSORS, repeat_layer_weights=True)


def _write_sharded_ckpt(tmpdir: str, shards: dict[str, dict[str, torch.Tensor]]) -> CkptDatabase:
    weight_map = {}
    for fname, tensors in shards.items():
        save_file(tensors, os.path.join(tmpdir, fname))
        for tname in tensors:
            weight_map[tname] = fname
    with open(os.path.join(tmpdir, "model.safetensors.index.json"), "w", encoding="utf-8") as f:
        json.dump({"metadata": {}, "weight_map": weight_map}, f)
    return CkptDatabase(tmpdir)


class RepeatLayerWeightsLoaderTest(unittest.TestCase):
    def _close_db(self, db: CkptDatabase) -> None:
        for f in db.pretrain_file_list:
            f.close_safetensor_handle()

    def test_heterogeneous_hy4_5l_fastsafetensors_and_guards(self):
        self.assertFalse(PyEnvConfigs().load_config.repeat_layer_weights)
        with tempfile.TemporaryDirectory() as tmp:
            def _make_layer_tensors(lid: int, dtype, is_moe: bool, is_indexed: bool):
                t = {f"model.layers.{lid}.self_attn.q_proj.weight": torch.full((4, 4), float(lid + 1), dtype=torch.bfloat16).to(dtype)}
                if is_moe:
                    t[f"model.layers.{lid}.mlp.experts.gate_up_proj"] = torch.full((2, 4, 4), float((lid + 1) * 5), dtype=torch.bfloat16).to(dtype)
                else:
                    t[f"model.layers.{lid}.mlp.down_proj.weight"] = torch.full((4, 4), float(lid + 1), dtype=torch.bfloat16)
                if is_indexed:
                    t[f"model.layers.{lid}.self_attn.indexer.wq.weight"] = torch.full((2, 4), float(lid + 10), dtype=torch.bfloat16)
                elif lid > 0:
                    t[f"model.layers.{lid}.self_attn.sink"] = torch.full((4,), float(lid + 20), dtype=torch.bfloat16)
                return t

            shards = {
                "shard_global.safetensors": {"model.embed_tokens.weight": torch.ones((4, 8), dtype=torch.bfloat16)},
                "shard_l0.safetensors": _make_layer_tensors(0, torch.bfloat16, False, True),
                "shard_l1.safetensors": _make_layer_tensors(1, torch.float8_e4m3fn, True, True),
                "shard_l2.safetensors": _make_layer_tensors(2, torch.float8_e4m3fn, True, False),
                "shard_l3.safetensors": _make_layer_tensors(3, torch.float8_e4m3fn, True, False),
                "shard_l4.safetensors": _make_layer_tensors(4, torch.float8_e4m3fn, True, True),
            }
            db = _write_sharded_ckpt(tmp, shards)
            self.addCleanup(self._close_db, db)

            def _make_layer_desc(lid: int):
                dtype = torch.bfloat16 if lid == 0 else torch.float8_e4m3fn
                mla = MlaConfig(head_num=64 if lid in (0, 2, 3) else 32, nope_head_dim=4, rope_head_dim=2, kv_lora_rank=4, v_head_dim=4, use_mla=True)
                descs = [MlaAttnAtomicWeight(name=W.attn_qkv_w, weights=[CkptWeightInfo("model.layers.{i}.self_attn.q_proj.weight", identity)], data_type=dtype, config=mla)]
                if lid in (0, 1, 4):
                    descs.append(AtomicWeight(name=W.hy4_indexer_wq, weights=[CkptWeightInfo("model.layers.{i}.self_attn.indexer.wq.weight", identity)], data_type=torch.bfloat16))
                else:
                    descs.append(AtomicWeight(name=W.hy4_attn_sink, weights=[CkptWeightInfo("model.layers.{i}.self_attn.sink", identity)], data_type=torch.bfloat16))
                if lid >= 1:
                    descs.append(MoeAtomicWeight(name=W.moe_w1, weights=[CkptWeightInfo("model.layers.{i}.mlp.experts.gate_up_proj", identity)], process_fun=stack_, data_type=dtype, config=MoeConfig(expert_num=2), stacked_ckpt_keys=True))
                else:
                    descs.append(AtomicWeight(name=W.ffn_w2, weights=[CkptWeightInfo("model.layers.{i}.mlp.down_proj.weight", identity)], data_type=torch.bfloat16))
                return descs

            mw_info = ModelWeightInfo(weights=[AtomicWeight(name=W.embedding, weights=[CkptWeightInfo("model.embed_tokens.weight", identity)], data_type=torch.bfloat16)], layer_weights=[_make_layer_desc(i) for i in range(5)])
            loader = _build_loader(db, mw_info, _build_load_config(db, 5, moe_layer_index=[1, 2, 3, 4], expert_num=2, phy_exp_num=2))
            loaded_layers, repeat_map = loader._build_repeat_layer_plan()
            self.assertEqual((loaded_layers, repeat_map), ([0, 1, 2], {3: 2, 4: 1}))
            self.assertEqual(set(ModelLoader._build_stacked_key_config(mw_info, [], layer_ids=loaded_layers).keys()), {"model.layers.1.mlp.experts.gate_up_proj", "model.layers.2.mlp.experts.gate_up_proj"})

            recorded = {}
            with patch("fastsafetensors.AutoLoader", _make_fake_autoloader(recorded)):
                weights = loader._load_from_fastsafetensor("cpu")
            self.assertEqual({os.path.basename(p) for p in recorded["files"]}, {"shard_global.safetensors", "shard_l0.safetensors", "shard_l1.safetensors", "shard_l2.safetensors"})
            self.assertNotIn("model.layers.3.mlp.experts.gate_up_proj", recorded["stacked_moe_tensors"])
            self.assertNotIn("model.layers.4.mlp.experts.gate_up_proj", recorded["stacked_moe_tensors"])
            for dst_id, src_id, disk_val in ((3, 2, 4.0), (4, 1, 5.0)):
                for k in weights.weights[src_id]:
                    self.assertTrue(_tensor_equal(weights.weights[src_id][k], weights.weights[dst_id][k]))
                    self.assertNotEqual(weights.weights[src_id][k].data_ptr(), weights.weights[dst_id][k].data_ptr())
                self.assertNotEqual(weights.weights[dst_id][W.attn_qkv_w].float()[0, 0].item(), disk_val)
                self.assertTrue(weights.weights[dst_id][W.moe_w1].is_shuffled)

            with self.assertRaisesRegex(Exception, "repeat_layer_weights"):
                loader.dump_weight_as_ft_style("cpu", tmp)
            ft_db = MagicMock(spec=CkptDatabase, preshuffled_keys=frozenset())
            ft_prefix = ModelWeights.layer_weight_prefix(0, 0, 0)
            ft_tensors = {f"{ft_prefix}{lid}.w": [torch.full((2, 2), float(lid + 1), dtype=torch.bfloat16)] for lid in range(5)}
            ft_db.get_pretrain_tensor_names.return_value = list(ft_tensors.keys())
            ft_db.load_tensors_by_prefix.return_value = ft_tensors
            ft_loader = _build_loader(ft_db, mw_info, _build_load_config(ft_db, 5, is_ft_style_weight=True))
            with self.assertLogs(level="WARNING") as logs:
                ft_weights = ft_loader._load_from_ft_style("cpu")
            self.assertTrue(any("ft_style" in line for line in logs.output))
            for lid in range(5):
                self.assertEqual(ft_weights.weights[lid]["w"][0, 0].item(), float(lid + 1))

    def test_pp_ranks_mixed_empty_and_nonempty_repeat_map_all_gather(self):
        with tempfile.TemporaryDirectory() as tmp:
            shards = {
                "shard_global.safetensors": {"model.embed_tokens.weight": torch.ones((4, 8), dtype=torch.bfloat16)},
            }
            for lid in range(5):
                shards[f"shard_l{lid}.safetensors"] = {
                    f"model.layers.{lid}.self_attn.q_proj.weight": torch.full((4, 4), float(lid + 1), dtype=torch.bfloat16),
                    f"model.layers.{lid}.mlp.experts.gate_up_proj": torch.full((2, 4, 4), float(lid + 1), dtype=torch.float8_e4m3fn),
                }
            db = _write_sharded_ckpt(tmp, shards)
            self.addCleanup(self._close_db, db)

            mla = MlaConfig(head_num=32, nope_head_dim=4, rope_head_dim=2, kv_lora_rank=4, v_head_dim=4, use_mla=True)
            layer_descs = [
                (
                    [
                        MlaAttnAtomicWeight(name=W.attn_qkv_w, weights=[CkptWeightInfo("model.layers.{i}.self_attn.q_proj.weight", identity)], data_type=torch.bfloat16, config=mla),
                    ]
                    if lid == 0
                    else [
                        MlaAttnAtomicWeight(name=W.attn_qkv_w, weights=[CkptWeightInfo("model.layers.{i}.self_attn.q_proj.weight", identity)], data_type=torch.bfloat16, config=mla),
                        MoeAtomicWeight(name=W.moe_w1, weights=[CkptWeightInfo("model.layers.{i}.mlp.experts.gate_up_proj", identity)], process_fun=stack_, data_type=torch.float8_e4m3fn, config=MoeConfig(expert_num=2), stacked_ckpt_keys=True),
                    ]
                )
                for lid in range(5)
            ]
            mw_info = ModelWeightInfo(
                weights=[AtomicWeight(name=W.embedding, weights=[CkptWeightInfo("model.embed_tokens.weight", identity)], data_type=torch.bfloat16)],
                layer_weights=layer_descs,
            )
            lc_rank0 = _build_load_config(db, 5, moe_layer_index=[1, 2, 3, 4], expert_num=2, phy_exp_num=2).model_copy(
                update={"layer_range": range(0, 2)}
            )
            loader0 = _build_loader(db, mw_info, lc_rank0)
            loaded0, repeat0 = loader0._build_repeat_layer_plan()
            self.assertEqual((list(loaded0), repeat0), ([0, 1], {}))

            recorded, gather_calls = {}, []

            def _fake_all_gather(out_list, obj):
                gather_calls.append(list(obj))
                out_list[0] = list(obj)
                out_list[1] = [2]

            with (
                patch("fastsafetensors.AutoLoader", _make_fake_autoloader(recorded)),
                patch("torch.distributed.is_initialized", return_value=True),
                patch("torch.distributed.group", SimpleNamespace(WORLD=SimpleNamespace(size=lambda: 2, rank=lambda: 0))),
                patch("torch.distributed.get_backend", return_value="gloo"),
                patch("torch.distributed.all_reduce"),
                patch("torch.distributed.get_world_size", return_value=2),
                patch("torch.distributed.all_gather_object", side_effect=_fake_all_gather),
            ):
                weights0 = loader0._load_from_fastsafetensor("cpu")

            self.assertEqual(gather_calls, [[0, 1]])
            self.assertEqual(
                set(recorded["stacked_moe_tensors"].keys()),
                {
                    "model.layers.1.mlp.experts.gate_up_proj",
                    "model.layers.2.mlp.experts.gate_up_proj",
                },
            )
            self.assertIn(W.attn_qkv_w, weights0.weights[0])
            self.assertIn(W.attn_qkv_w, weights0.weights[1])

    def test_closure_freevars_distinguish_repeated_layer_archetypes(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = _write_sharded_ckpt(tmp, {"shard.safetensors": {}})
            self.addCleanup(self._close_db, db)

            def _make_scale_fn(layer_idx: int):
                offset = layer_idx + 1

                def _fn(tensors):
                    return tensors[0] * offset

                return _fn

            layer_descs = [
                [
                    AtomicWeight(
                        name=W.attn_qkv_w,
                        weights=[CkptWeightInfo("model.layers.{i}.q.weight", _make_scale_fn(lid))],
                        process_fun=_make_scale_fn(lid),
                        data_type=torch.bfloat16,
                    )
                ]
                for lid in range(3)
            ]
            mw_info = ModelWeightInfo(weights=[], layer_weights=layer_descs)
            loader = _build_loader(db, mw_info, _build_load_config(db, 3))
            loaded, repeat_map = loader._build_repeat_layer_plan()
            self.assertEqual(list(loaded), [0, 1, 2])
            self.assertEqual(repeat_map, {})


if __name__ == "__main__":
    unittest.main()
