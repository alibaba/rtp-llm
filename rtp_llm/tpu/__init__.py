"""TPU backend stack: dual-plane C++ engine (Py3.10) <-> TPU worker (Py3.12 JAX/torchax).

Layer layout:
- ``protocol.py`` (L0): stdlib-only RPC framing + ``WorkerClient`` (Py3.10/3.12).
- ``mamba_budget.py`` (L0): stdlib-only compact Mamba/recurrent state budget math.
- ``worker/server.py`` (L1): worker RPC server entry (``python -m rtp_llm.tpu.worker.server``).
- ``engine/`` (L2): engine-side proxy, PD seam, spawn, and model registrations (no worker imports).
- ``worker/`` (L3): Py3.12 JAX/torchax kernels, runners, and KV/MTP runtime (no engine imports).

Package root import triggers zero third-party dependencies.
"""
