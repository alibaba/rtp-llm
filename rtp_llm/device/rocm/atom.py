"""ATOM vendor package loading.

Importing ``atom.plugin.rtpllm.models`` is what registers ATOM's model classes
in ``_model_factory``, so it must happen before the backend table's target name
can be resolved. A missing wheel degrades to the native implementation instead
of breaking startup.
"""

import importlib
import logging

from rtp_llm.device.rocm.common import ATOM_MODELS


def load_atom() -> bool:
    """Import ATOM so its ``register_model`` calls have run.

    ``importlib`` caches its work, so repeated calls are a ``sys.modules``
    lookup; a failed import is retried, which keeps a transient failure
    recoverable.
    """
    try:
        importlib.import_module(ATOM_MODELS)
    except (ImportError, OSError) as exc:
        logging.warning(
            "this model is routed to ATOM but %s is unavailable (%s); "
            "falling back to the native implementation",
            ATOM_MODELS,
            exc,
        )
        return False
    return True
