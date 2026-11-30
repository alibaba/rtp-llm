"""Fixed-grid Qwen4 image forward with the serving model's position IDs."""

import hashlib
import json
import logging
from pathlib import Path

import torch


class FixedGridImages:
    def __init__(self, model, config, device):
        self.model = model
        torch.classes.load_library(config.vit_aoti_bridge)
        graph = Path(config.vit_aoti_model)
        manifest_path = graph.with_suffix(".inputs.json")
        self.workers = None
        device = torch.device(device)
        if manifest_path.is_file():
            weights = self._bind_weights(graph, manifest_path, device)
        elif graph.name == "vit-external.so":
            raise ValueError(f"Missing ViT weight manifest {manifest_path}")
        else:
            weights = []
        try:
            worker_class = torch.classes.mi308x_aoti.FixedGridWorkers
        except RuntimeError:
            if weights:
                raise RuntimeError("Rebuild the ViT bridge to use a weight-input graph")
            logging.warning(
                "Legacy ViT bridge uses Python forward callbacks; rebuild to enable native tasks"
            )
            self.runner = torch.classes.mi308x_aoti.FixedGridEncoder(
                str(graph), config.vit_cpp_streams, device.index
            ).run
        else:
            # The lane threads read the existing tower weights on their own streams.
            torch.cuda.synchronize(device)
            self.workers = worker_class(
                str(graph), config.vit_cpp_streams, device.index, weights
            )
            from torch.utils._pytree import treespec_loads

            if treespec_loads(self.workers.input_spec()).num_leaves != len(weights) + 1:
                self.workers.stop()
                raise ValueError(
                    "ViT graph input count does not match its weight bindings"
                )
            self.workers.start()
            self.runner = self.workers.encode
        self.position = model.get_position_ids(torch.tensor([[1, 40, 18]]))[0]

        logging.info(
            "Loaded Qwen4 fixed-grid ViT %s on %s", config.vit_aoti_model, device
        )

    @torch.no_grad()
    def _bind_weights(self, graph, manifest_path, device):
        from .export import Encoder

        manifest = json.loads(manifest_path.read_text())
        if hashlib.sha256(graph.read_bytes()).hexdigest() != manifest["graph_sha256"]:
            raise ValueError("ViT graph and weight manifest do not match")
        state = Encoder(self.model.visual, [[1, 40, 18]]).state_dict()
        weights = []
        for name, shape, stride, dtype in manifest["weights"]:
            tensor = state[name]
            if (
                list(tensor.shape),
                list(tensor.stride()),
                str(tensor.dtype),
                tensor.device,
            ) != (shape, stride, dtype, device):
                raise ValueError(f"ViT weight layout mismatch: {name}")
            weights.append(tensor)
        return weights

    def supports(self, pixels, grids):
        return (
            self.model._data_type == torch.bfloat16
            and pixels.shape == (720, 1536)
            and grids.tolist() == [[1, 40, 18]]
        )

    @torch.inference_mode()
    def __call__(self, inputs):
        outputs = []
        for pixels, grids in inputs:
            if self.supports(pixels, grids):
                patches = pixels.to(self.model._device, dtype=torch.bfloat16)
                with torch.profiler.record_function("vit.aoti.forward"):
                    embedded = [self.runner(patches.contiguous())]
            else:
                embedded = self.model._encode_images(pixels, grids)
            outputs.extend(zip(embedded, self.model.get_position_ids(grids)))
        return outputs
