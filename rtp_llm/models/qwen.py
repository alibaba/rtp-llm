import json
import os

from rtp_llm.config.model_config import ModelConfig
from rtp_llm.model_factory_register import register_model
from rtp_llm.models.base_model import BaseModel


def hidden_to_inter(hidden_size):
    ffn_m = 256
    return int((int(4 * 2 / 3 * hidden_size) * 2 + ffn_m - 1) // ffn_m * ffn_m / 2)


class QWenBase(BaseModel):
    def support_cuda_graph(self) -> bool:
        return True

    @staticmethod
    def _common_config(config: ModelConfig, ckpt_path: str) -> ModelConfig:
        config.ckpt_path = ckpt_path
        config.attn_config.rope_config.dim = 128
        config.attn_config.rope_config.style = 1
        config.has_pre_decoder_layernorm = False
        config.layernorm_eps = 1e-5
        config.special_tokens.bos_token_id = -1
        config.special_tokens.eos_token_id = 151643
        # <|im_start|> and <|im_end|>
        config.special_tokens.stop_words_id_list = [[151645], [151644]]
        QWen._from_hf(config, ckpt_path)
        return config

    @staticmethod
    def _from_hf(config: ModelConfig, ckpt_path: str):
        config_path = os.path.join(ckpt_path, "config.json")
        if not os.path.exists(config_path):
            return
        with open(config_path) as reader:
            content = reader.read()
            config_json = json.loads(content)

        config.attn_config.head_num = config_json.get(
            "n_head",
            config_json.get("num_attention_heads", config.attn_config.head_num),
        )  # 如果2者不一致就是 attention sparse场景,headnum不能用attention的heads
        config.attn_config.kv_head_num = config.attn_config.head_num
        config.attn_config.size_per_head = config_json.get(
            "kv_channels", config.attn_config.size_per_head
        )
        config.hidden_size = config_json.get("hidden_size", config.hidden_size)
        config.inter_size = int(
            config_json.get(
                "intermediate_size",
                config_json.get(
                    "ffn_hidden_size",
                    hidden_to_inter(
                        config.attn_config.head_num * config.attn_config.size_per_head
                    )
                    * 2,
                ),
            )
            / 2
        )
        config.layernorm_eps = config_json.get(
            "layer_norm_epsilon", config.layernorm_eps
        )
        config.num_layers = config_json.get(
            "num_hidden_layers", config_json.get("n_layer", config.num_layers)
        )
        config.vocab_size = config_json.get(
            "vocab_size", config_json.get("padded_vocab_size", config.vocab_size)
        )
        config.attn_config.rope_config.base = config_json.get("rotary_emb_base", 10000)
        config.attn_config.rope_config.dim = config.attn_config.size_per_head
        config.special_tokens.eos_token_id = config_json.get(
            "eos_token_id", config.special_tokens.eos_token_id
        )
        config.tie_word_embeddings = config_json.get("tie_word_embeddings", False)

        if config_json.get("use_dynamic_ntk"):
            config.attn_config.rope_config.style = 4
        config.attn_config.rope_config.max_pos = config_json.get("seq_length", 8192)
        config.attn_config.use_logn_attn = config_json.get("use_logn_attn")


class QWen(QWenBase):
    @classmethod
    def _create_config(cls, ckpt_path: str) -> ModelConfig:
        config = ModelConfig()
        config.vocab_size = 152064
        config.max_seq_len = 8192
        QWenBase._common_config(config, ckpt_path)
        assert (
            config.attn_config.head_num > 0
            and config.attn_config.kv_head_num > 0
            and config.attn_config.size_per_head > 0
            and config.num_layers > 0
        ), "error config"
        return config


class QWen_7B(QWenBase):
    @classmethod
    def _create_config(cls, ckpt_path: str) -> ModelConfig:
        config = ModelConfig()
        config.attn_config.head_num = 32
        config.attn_config.kv_head_num = 32
        config.attn_config.size_per_head = 128
        config.num_layers = 32
        config.inter_size = hidden_to_inter(4096)  # 11008
        config.vocab_size = 151936
        config.max_seq_len = 8192
        QWenBase._common_config(config, ckpt_path)
        return config


class QWen_13B(QWenBase):
    @classmethod
    def _create_config(cls, ckpt_path: str) -> ModelConfig:
        config = ModelConfig()
        config.attn_config.head_num = 40
        config.attn_config.kv_head_num = 40
        config.attn_config.size_per_head = 128
        config.num_layers = 40
        config.inter_size = hidden_to_inter(5120)  # 13696
        config.vocab_size = 152064
        config.max_seq_len = 8192
        QWenBase._common_config(config, ckpt_path)
        return config


class QWen_1B8(QWenBase):
    @classmethod
    def _create_config(cls, ckpt_path: str) -> ModelConfig:
        config = ModelConfig()
        config.attn_config.head_num = 16
        config.attn_config.kv_head_num = 16
        config.attn_config.size_per_head = 128
        config.num_layers = 24
        config.inter_size = hidden_to_inter(2048)  # 5504
        config.vocab_size = 151936
        config.max_seq_len = 2048
        QWenBase._common_config(config, ckpt_path)
        return config


register_model("qwen", QWen, ["QWenLMHeadModel"])
register_model("qwen_7b", QWen_7B)
register_model("qwen_13b", QWen_13B)
register_model("qwen_1b8", QWen_1B8)
