"""ERNIE-5.5-Flash model family (baidu/ERNIE-5.5-Flash-Base & Preview).

Registration surface:
  * ``ernie5_5`` / ``ernie5_5_moe``  — target model (Ernie5_5_MoeForCausalLM)
  * ``ernie5_5_mtp``                 — ECHO MTP draft (single depth)
  * ``ernie5_5_dspark``              — DSpARK block-diffusion draft (Preview)

Model descriptors, weight descriptors, KV cache layout, and Python execution
modules live under their respective ``ernie55/`` directories with ``__init__``
re-exports.
"""

from rtp_llm.models.ernie55.desc import Ernie55, Ernie55DSpark, Ernie55Mtp
from rtp_llm.models.ernie55.weight import (
    Ernie55DSparkWeight,
    Ernie55MtpWeight,
    Ernie55Weight,
)

__all__ = [
    "Ernie55",
    "Ernie55DSpark",
    "Ernie55Mtp",
    "Ernie55Weight",
    "Ernie55MtpWeight",
    "Ernie55DSparkWeight",
]
