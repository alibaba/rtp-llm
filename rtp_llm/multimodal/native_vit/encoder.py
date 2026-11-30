"""Compiled Qwen4 image forward with the serving model's geometry and position IDs."""

from collections import OrderedDict
import hashlib
import threading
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
        self.dynamic = False
        self._geometry = OrderedDict()
        self._geometry_bytes = 0
        self._geometry_lock = threading.Lock()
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
                tables = self._tables((1, 40, 18))
                torch.cuda.current_stream(device).synchronize()
                self.workers.start_dynamic(list(tables))
                self.runner = self.workers.encode_dynamic
            else:
                self.workers.start()
                self.runner = self.workers.encode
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
        # Geometry depends on H and W independently, even for equal patch counts.
        # Keep resident tables bounded across all lanes in this process.
        with self._geometry_lock:
            tower = self.model.visual
            stream = torch.cuda.current_stream(tower.device)
            cached = self._geometry.get(grid)
            if cached is not None:
                tables, ready, _ = cached
                stream.wait_event(ready)
                self._geometry.move_to_end(grid)
                return tables
            shape = [list(grid)]
            tables = tuple(
                t.contiguous()
                for t in (
                    tower._compute_pos_embed(shape),
                    *tower._compute_rotary_emb(shape),
                )
            )
            size = sum(t.numel() * t.element_size() for t in tables)
            ready = stream.record_event()
            while self._geometry and self._geometry_bytes + size > 256 * 1024**2:
                _, (_, _, evicted) = self._geometry.popitem(last=False)
                self._geometry_bytes -= evicted
            if size <= 256 * 1024**2:
                self._geometry[grid] = tables, ready, size
                self._geometry_bytes += size
            return tables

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
        return [pixels, *self._tables(tuple(grid.tolist()[0]))]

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
                    if self.dynamic:
                        # The eager/mixed batch may evict a table before this
                        # asynchronous launch finishes on the caller's stream.
                        stream = torch.cuda.current_stream(self.model.visual.device)
                        for table in patches[1:]:
                            table.record_stream(stream)
            else:
                embedded = self.model._encode_images(pixels, grids)
            outputs.extend(zip(embedded, self.model.get_position_ids(grids)))
        return outputs
