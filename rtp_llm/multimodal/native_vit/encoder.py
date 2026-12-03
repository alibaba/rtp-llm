"""Compiled Qwen4 image forward with the serving model's geometry and position IDs."""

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
        self.graph_path = graph
        manifest_path = graph.with_suffix(".inputs.json")
        self.workers = None
        device = torch.device(device)
        self.dynamic = False
        if manifest_path.is_file():
            weights = self._bind_weights(graph, manifest_path, device)
        elif graph.name in ("vit-external.so", "vit-dynamic.so"):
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

            image_arity = 4 if self.dynamic else 1
            if (
                treespec_loads(self.workers.input_spec()).num_leaves
                != len(weights) + image_arity
            ):
                self.workers.stop()
                raise ValueError(
                    "ViT graph input count does not match its weight bindings"
                )
            if self.dynamic:
                tables = self._tables([[1, 40, 18]])
                torch.cuda.current_stream(device).synchronize()
                self.workers.start_dynamic(list(tables))
                self.runner = self.workers.encode_dynamic
            else:
                self.workers.start()
                self.runner = self.workers.encode
        if not self.dynamic:
            self.position = model.get_position_ids(torch.tensor([[1, 40, 18]]))[0]

        logging.info(
            "Loaded Qwen4 compiled ViT %s on %s", config.vit_aoti_model, device
        )

    @torch.no_grad()
    def _bind_weights(self, graph, manifest_path, device):
        from .export import DynamicEncoder, Encoder

        manifest = json.loads(manifest_path.read_text())
        if hashlib.sha256(graph.read_bytes()).hexdigest() != manifest["graph_sha256"]:
            raise ValueError("ViT graph and weight manifest do not match")
        layout = manifest.get("input_layout")
        if layout not in (None, "dynamic_spatial_v1"):
            raise ValueError(f"Unknown ViT input layout: {layout}")
        self.dynamic = layout == "dynamic_spatial_v1"
        if self.dynamic:
            if manifest.get("patch_range") != [8, 65536]:
                raise ValueError("Unexpected ViT graph patch range")
            state = DynamicEncoder(self.model.visual).state_dict()
        else:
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

    @torch.inference_mode()
    def _tables(self, grid):
        tower = self.model.visual
        _, height, width = grid[0]
        position = tower._compute_pos_embed(grid).contiguous()
        # Generate ATOM's merge-ordered RoPE coordinates for this image. Its
        # general-purpose rot_pos_ids helper memoizes CPU tensors by resolution.
        merge = tower.spatial_merge_size
        index = torch.arange(height * width, device="cpu")
        tile, offset = index // (merge * merge), index % (merge * merge)
        row = (tile // (width // merge)) * merge + offset // merge
        col = (tile % (width // merge)) * merge + offset % merge

        rotary_dim = tower.head_dim // 2
        channels = torch.arange(0, rotary_dim, 2, dtype=torch.float32, device="cpu")
        inv_freq = 1.0 / (10000.0 ** (channels / rotary_dim))
        axis = torch.arange(max(height, width), dtype=torch.float32, device="cpu")
        frequencies = torch.outer(axis, inv_freq)
        angles = torch.cat((frequencies[row], frequencies[col]), dim=1).repeat(1, 2)
        return position, angles.cos().to(position), angles.sin().to(position)

    def supports(self, pixels, grids):
        if not self.dynamic:
            return (
                self.model._data_type == torch.bfloat16
                and pixels.shape == (720, 1536)
                and grids.tolist() == [[1, 40, 18]]
            )
        if (
            self.model._data_type != torch.bfloat16
            or grids.dtype not in (torch.int32, torch.int64)
            or grids.shape != (1, 3)
            or pixels.ndim != 2
        ):
            return False
        t, h, w = grids.tolist()[0]
        return (
            t == 1
            and h > 0
            and w > 0
            and h % 2 == w % 2 == 0
            and 8 <= h * w <= 65536
            and pixels.shape == (h * w, 1536)
        )

    def dynamic_inputs(self, pixels, grid):
        return [pixels, *self._tables(grid.tolist())]

    @torch.inference_mode()
    def __call__(self, inputs):
        outputs = []
        for pixels, grids in inputs:
            if self.supports(pixels, grids):
                patches = (
                    self.dynamic_inputs(pixels, grids)
                    if self.dynamic
                    else pixels.to(
                        self.model._device, dtype=torch.bfloat16
                    ).contiguous()
                )
                with torch.profiler.record_function("vit.aoti.forward"):
                    embedded = [self.runner(patches)]
                logging.info(
                    "ViT execution stage=forward backend=aoti graph=%s mode=callback",
                    self.graph_path,
                )
            else:
                embedded = self.model._encode_images(pixels, grids)
            outputs.extend(zip(embedded, self.model.get_position_ids(grids)))
        return outputs
