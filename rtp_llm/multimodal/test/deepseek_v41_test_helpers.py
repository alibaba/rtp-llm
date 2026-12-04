from rtp_llm.config.dsv41_config import V41Config


def tiny_config():
    return V41Config.from_dict(
        {
            "text_config": {
                "hidden_size": 8,
                "vocab_size": 129280,
                "max_position_embeddings": 128,
            },
            "vision_config": {
                "hidden_size": 8,
                "intermediate_size": 16,
                "num_attention_heads": 2,
                "num_hidden_layers": 1,
                "patch_size": 14,
                "downsample_ratio": 3,
                "rope_theta": 10000.0,
                "max_image_tokens": 1024,
                "min_pixels": 295936,
            },
            "quantization_config": {},
            "dtype": "bfloat16",
            "bos_token_id": 0,
            "eos_token_id": 1,
            "pad_token_id": 2,
            "image_token_id": 129264,
        }
    )
