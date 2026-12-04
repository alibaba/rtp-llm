from typing import TYPE_CHECKING, Any, Optional

if TYPE_CHECKING:
    from rtp_llm.config.model_config import ModelConfig


class ProposeModel:
    def __init__(
        self,
        sp_type: str,
        gen_num_per_circle: int,
        model: Optional[Any] = None,
        *,
        model_config: Optional["ModelConfig"] = None,
    ):
        self.model = model
        self.model_config = model.model_config if model is not None else model_config
        self.sp_type = sp_type
        self.gen_num_per_circle = gen_num_per_circle
