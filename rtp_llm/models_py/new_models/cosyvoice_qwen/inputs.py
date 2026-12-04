"""Inject external speech features only at the model's embedding stage."""

import torch


def embed_external_features(embedding, injector, inputs):
    ids = inputs.input_ids
    embedding_inputs = inputs.embedding_inputs
    mask = None if embedding_inputs is None else embedding_inputs.text_tokens_mask
    if mask is not None and mask.numel():
        if mask.shape != ids.shape:
            raise ValueError("CosyVoice text_tokens_mask must match input_ids")
        mask = mask.to(device=ids.device, dtype=torch.bool)
        # Speech placeholders (-200) are not entries in either vocabulary.
        hidden = embedding(torch.where(mask, ids, 0)) * mask.unsqueeze(-1)
    else:
        hidden = embedding(ids)
    multimodal = inputs.multimodal_inputs
    features = None if multimodal is None else multimodal.multimodal_features
    if not features:
        return hidden
    return injector(hidden, features, multimodal.mm_features_locs)
