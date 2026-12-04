import json
import logging
import os
import re
import shlex
import shutil
import tempfile
from typing import Any, Dict

from smoke.common_def import REL_PATH


def create_temporary_copy(rel_path: str, preserve_path: bool = False):
    match = re.match(r"^data:[^,]*;base64,", rel_path)
    if match:
        return rel_path
    if rel_path.startswith("http"):
        return rel_path
    path = os.path.abspath(os.path.join(REL_PATH, rel_path))
    if preserve_path:
        return path
    tmp = tempfile.NamedTemporaryFile(delete=False)
    shutil.copy2(path, tmp.name)
    return tmp.name


def save_logits() -> bool:
    return os.environ.get("SAVE_LOGITS", "False") == "True"


def save_hidden_states() -> bool:
    return os.environ.get("SAVE_HIDDEN_STATES", "False") == "True"


def save_response() -> bool:
    return os.environ.get("SAVE_RESPONSE", "False") == "True"


def no_compare() -> bool:
    return save_hidden_states() or save_logits() or save_response()


_PROMPT_CACHE = None


def _load_prompt_candidates():
    global _PROMPT_CACHE
    if _PROMPT_CACHE is not None:
        return _PROMPT_CACHE
    candidates_path = os.path.join(REL_PATH, "data", "prompt_candidates.json")
    if not os.path.exists(candidates_path):
        _PROMPT_CACHE = {}
        return _PROMPT_CACHE
    with open(candidates_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    _PROMPT_CACHE = {k: v["content"] for k, v in data.get("prompts", {}).items()}
    logging.info(
        "Loaded %d prompt candidates from %s", len(_PROMPT_CACHE), candidates_path
    )
    return _PROMPT_CACHE


_SMOKE_FUSE_HF_PREFIX = "/mnt/fuse/smoke-test/hf/"
_SMOKE_3FS_MODELS_ROOT = os.environ.get("SMOKE_LOCAL_MODELS_ROOT", "")
_SMOKE_ARG_PATH_FLAGS = (
    "--sp_checkpoint_path",
    "--checkpoint_path",
    "--tokenizer_path",
)


def resolve_prompt_refs(obj: Any) -> Any:
    """Recursively replace '$prompt:xxx' references with actual prompt content."""
    if isinstance(obj, str) and obj.startswith("$prompt:"):
        pid = obj[len("$prompt:") :]
        prompts = _load_prompt_candidates()
        if pid not in prompts:
            raise ValueError(
                f"Unknown prompt candidate ID: '{pid}'. Available: {list(prompts.keys())}"
            )
        return prompts[pid]
    elif isinstance(obj, dict):
        return {
            k: (v if k == "_prompt_source" else resolve_prompt_refs(v))
            for k, v in obj.items()
        }
    elif isinstance(obj, list):
        return [resolve_prompt_refs(v) for v in obj]
    return obj


def resolve_smoke_ckpt_path(
    path: str,
    fuse_prefix: str = _SMOKE_FUSE_HF_PREFIX,
    threefs_root: str = _SMOKE_3FS_MODELS_ROOT,
) -> str:
    """Resolve a missing FUSE HF cache path to the 3FS model mirror if present."""
    if not path or os.path.exists(path):
        return path
    if not threefs_root or not path.startswith(fuse_prefix):
        return path
    leaf = path[len(fuse_prefix) :].strip("/")
    parts = leaf.split("--")
    if len(parts) >= 2 and parts[1]:
        candidate = os.path.join(threefs_root, parts[1])
        if os.path.isdir(candidate):
            logging.info(
                "Resolved missing FUSE checkpoint %s -> 3FS %s", path, candidate
            )
            return candidate
    return path


def resolve_smoke_args_str_ckpt_paths(
    raw_args: str,
    fuse_prefix: str = _SMOKE_FUSE_HF_PREFIX,
    threefs_root: str = _SMOKE_3FS_MODELS_ROOT,
) -> str:
    """Resolve missing FUSE checkpoint flags in a shell-tokenized smoke_args string."""
    if not raw_args or fuse_prefix not in raw_args:
        return raw_args
    tokens = shlex.split(raw_args)
    resolved = []
    idx = 0
    while idx < len(tokens):
        tok = tokens[idx]
        if tok in _SMOKE_ARG_PATH_FLAGS and idx + 1 < len(tokens):
            resolved.append(tok)
            resolved.append(
                resolve_smoke_ckpt_path(tokens[idx + 1], fuse_prefix, threefs_root)
            )
            idx += 2
            continue
        rewritten = tok
        for flag in _SMOKE_ARG_PATH_FLAGS:
            prefix = flag + "="
            if tok.startswith(prefix):
                rewritten = prefix + resolve_smoke_ckpt_path(
                    tok[len(prefix) :], fuse_prefix, threefs_root
                )
                break
        resolved.append(rewritten)
        idx += 1
    return shlex.join(resolved)


def resolve_smoke_args_dict_ckpt_paths(
    role_args: Dict[str, str],
    fuse_prefix: str = _SMOKE_FUSE_HF_PREFIX,
    threefs_root: str = _SMOKE_3FS_MODELS_ROOT,
) -> Dict[str, str]:
    """Resolve missing FUSE checkpoint flags for every role in a smoke_args dict."""
    return {
        role: resolve_smoke_args_str_ckpt_paths(val, fuse_prefix, threefs_root)
        for role, val in role_args.items()
    }
