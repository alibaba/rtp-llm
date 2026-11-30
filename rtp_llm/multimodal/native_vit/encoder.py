"""Fixed-grid Qwen4 image forward with the serving model's position IDs."""

import logging

import torch


class FixedGridImages:
    def __init__(self, model, config, device):
        self.model = model
        torch.classes.load_library(config.vit_aoti_bridge)
        self.runner = torch.classes.mi308x_aoti.FixedGridEncoder(
            config.vit_aoti_model, config.vit_cpp_streams, torch.device(device).index
        )

        logging.info(
            "Loaded Qwen4 fixed-grid ViT %s on %s", config.vit_aoti_model, device
        )

    @torch.inference_mode()
    def __call__(self, inputs):
        outputs = []
        for pixels, grids in inputs:
            cpu_grids = grids.cpu()
            if (
                cpu_grids.tolist() == [[1, 40, 18]]
                and pixels.shape == (720, 1536)
                and self.model._data_type == torch.bfloat16
            ):
                patches = pixels.to(self.model._device, dtype=torch.bfloat16)
                with torch.profiler.record_function("vit.aoti.forward"):
                    embedded = [self.runner.run(patches.contiguous())]
            else:
                embedded = self.model._encode_images(pixels, grids)
            outputs.extend(zip(embedded, self.model.get_position_ids(grids)))
        return outputs
