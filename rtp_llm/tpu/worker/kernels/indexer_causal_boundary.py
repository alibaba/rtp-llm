# SPDX-License-Identifier: Apache-2.0
"""indexer 因果压缩边界——两 vendored 血统共用的单源决策面（U-A1 修复）。"""

import os

LEGACY_BOUNDARY_ENV = "TPU_INDEXER_LEGACY_BOUNDARY"


def legacy_boundary_enabled(env=None) -> bool:
    """逃生门解析：absent / ``"0"`` = False（修复形）；``"1"`` = True（旧式）。"""
    environ = os.environ if env is None else env
    raw = environ.get(LEGACY_BOUNDARY_ENV)
    if raw is None or raw == "0":
        return False
    if raw == "1":
        return True
    raise ValueError(
        f"{LEGACY_BOUNDARY_ENV} 只接受 absent / \"0\" / \"1\""
        f"（absent = 修复形默认，\"1\" = 旧式逃生），got {raw!r}"
    )


def causal_group_limit(token_pos, compression_ratio, *, legacy=None):
    """token 可见压缩组数的 exclusive 上界。"""
    if legacy is None:
        legacy = legacy_boundary_enabled()
    if legacy:
        return token_pos // compression_ratio + 1
    return (token_pos + 1) // compression_ratio
