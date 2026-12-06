"""Hy4-flash (hy_v4_flash) multimodal mixin package.

Importing this package registers the Hy4-flash vision mixin under the
``hy_v4_flash`` model type. Mixin discovery is import-driven:
``get_multimodal_mixin_cls`` imports ``rtp_llm.multimodal.multimodal_mixins``
once on a lookup miss, and that package only pulls members in through its
explicit imports — the activation wiring is the one-line import
``from .hy4flash.hy4flash_mixin import Hy4FlashMixin`` in
``rtp_llm/multimodal/multimodal_mixins/__init__.py`` (kept out of this
package's write set; add it there to make the mixin discoverable).
"""

from .hy4flash_mixin import Hy4FlashMixin, Hy4FlashVitWeights, Hy4MixinLoader
from .hy4flash_processor import Hy4ProcessorConfig
from .hy4flash_vision import Hy4FlashVisionEmbedding

__all__ = [
    "Hy4FlashMixin",
    "Hy4FlashVisionEmbedding",
    "Hy4FlashVitWeights",
    "Hy4MixinLoader",
    "Hy4ProcessorConfig",
]
