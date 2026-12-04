"""Resolved reader notification through real HF checkpoint loading."""

import json
import os
import tempfile
import unittest
from types import SimpleNamespace

import torch
from safetensors.torch import save_file

from rtp_llm.models_py.model_loader import NewLoaderConfig, NewModelLoader
from rtp_llm.models_py.module_base import CheckpointModelMixin, RtpModule
from rtp_llm.models_py.registry import register_model


@register_model("_checkpoint_source_notification_test")
class SourceOwner(CheckpointModelMixin, RtpModule):
    def __init__(self, config, load):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.empty(2, 3))
        self.source = None
        self.events = []
        self.reject = config.reject

    def set_checkpoint_source(self, method):
        if self.reject:
            raise RuntimeError("auxiliary reader rejected")
        self.source = method
        self.events.append(("selected", method))

    def load_weights(self, weights):
        if self.source is None:
            raise RuntimeError("notification must precede weight dispatch")
        self.events.append(("read", self.source))
        return super().load_weights(weights)

    def process_weights_after_loading(self):
        self.events.append(("processed", self.source))


class CheckpointSourceTest(unittest.TestCase):
    def load(self, *, requested="scratch", reject=False):
        with tempfile.TemporaryDirectory() as root:
            value = torch.arange(6, dtype=torch.float32).reshape(2, 3)
            save_file({"weight": value}, os.path.join(root, "model.safetensors"))
            loader = NewModelLoader(
                SimpleNamespace(
                    model_type="_checkpoint_source_notification_test",
                    reject=reject,
                    ptuning_path="",
                    is_mtp=False,
                ),
                NewLoaderConfig(
                    device="cpu", load_method=requested, compute_dtype=torch.float32
                ),
                model_path=root,
            )
            model = loader.load()
            torch.testing.assert_close(model.weight, value)
            return loader, model

    def test_hf_auto_publishes_actual_reader_before_dispatch(self):
        for requested in ("auto", "scratch"):
            with self.subTest(requested=requested):
                loader, model = self.load(requested=requested)
                self.assertEqual(
                    model.events,
                    [
                        ("selected", "scratch"),
                        ("read", "scratch"),
                        ("processed", "scratch"),
                    ],
                )
                self.assertEqual(loader._selected_load_method.value, "scratch")

    def test_hook_failure_aborts_before_any_read(self):
        with self.assertRaisesRegex(RuntimeError, "auxiliary reader rejected"):
            self.load(reject=True)

    def test_ft_style_checkpoint_is_rejected_with_clear_error(self):
        with tempfile.TemporaryDirectory() as root:
            value = torch.arange(6, dtype=torch.float32).reshape(2, 3)
            save_file(
                {"rank_0_0_0.global.weight": value},
                os.path.join(root, "model.safetensors"),
            )
            with open(
                os.path.join(root, "model.safetensors.index.json"), "w"
            ) as stream:
                json.dump(
                    {
                        "is_ft_style_weight": True,
                        "weight_map": {"rank_0_0_0.global.weight": "model.safetensors"},
                    },
                    stream,
                )
            loader = NewModelLoader(
                SimpleNamespace(
                    model_type="_checkpoint_source_notification_test",
                    reject=False,
                    ptuning_path="",
                    is_mtp=False,
                ),
                NewLoaderConfig(
                    device="cpu", load_method="scratch", compute_dtype=torch.float32
                ),
                model_path=root,
            )
            with self.assertRaisesRegex(ValueError, "is_ft_style_weight=true"):
                loader.load()


if __name__ == "__main__":
    unittest.main()
