"""ERNIE-5.5 model_desc package (GptModelBase subclasses)."""

from rtp_llm.models_py.model_desc.ernie55.dspark_model import Ernie55DSparkModel
from rtp_llm.models_py.model_desc.ernie55.model import Ernie55Model
from rtp_llm.models_py.model_desc.ernie55.mtp_model import Ernie55MtpModel

__all__ = ["Ernie55DSparkModel", "Ernie55Model", "Ernie55MtpModel"]
