"""Tokenizer-owned SID vocabulary and grammar for constraint-tree publication."""

import hashlib
import json
import os
import re


def sid_mapping_json(tokenizer):
    raw = (
        tokenizer.get_real_tokenizer()
        if hasattr(tokenizer, "get_real_tokenizer")
        else tokenizer
    )
    if raw is None or not hasattr(raw, "get_vocab") or not hasattr(raw, "__len__"):
        return "{}"
    vocab = raw.get_vocab()
    vocab_size = len(raw)
    eos = getattr(tokenizer, "eos_token_id", None)
    configured = os.environ.get("CONSTRAINT_TREE_CODEBOOK_CONFIG", "").strip()
    config = json.loads(configured) if configured else None
    if configured and not isinstance(config, dict):
        raise ValueError("constraint-tree codebook configuration must be an object")
    if config is not None:
        allowed = {
            "format",
            "symbol_template",
            "levels",
            "level_base",
            "start_token",
            "start_token_id",
            "end_token",
            "end_token_id",
        }
        if not isinstance(config, dict) or set(config) - allowed:
            raise ValueError("invalid constraint-tree codebook configuration fields")
        template = config.get("symbol_template", "")
        if not isinstance(template, str):
            raise ValueError("invalid SID symbol template")
        levels = config.get("levels", 0)
        base = config.get("level_base", 0)
        remainder = template.replace("{value}", "").replace("{level}", "")
        if (
            config.get("format") != "symbol_template"
            or not isinstance(template, str)
            or not re.fullmatch(r"[!-~]{1,128}", template)
            or template.count("{value}") != 1
            or template.count("{level}") > 1
            or "{" in remainder
            or "}" in remainder
            or "{level}{value}" in template
            or "{value}{level}" in template
            or type(levels) is not int
            or not 1 <= levels <= 64
            or type(base) is not int
            or not 0 <= base <= 1_000_000
        ):
            raise ValueError("invalid SID codebook descriptor")
        descriptor = dict(
            format="symbol_template",
            symbol_template=template,
            levels=levels,
            level_base=base,
        )
    else:
        template, levels, base, descriptor = "C{value}", 2, 0, None

    def boundary(name, default):
        symbol = config.get(name + "_token") if config is not None else None
        explicit = config.get(name + "_token_id") if config is not None else None
        if symbol is not None:
            if not isinstance(symbol, str) or symbol not in vocab:
                raise ValueError("unknown codebook " + name + " token")
            mapped = vocab[symbol]
            if explicit is not None and explicit != mapped:
                raise ValueError("codebook " + name + " token and ID disagree")
            explicit = mapped
        result = default if explicit is None else explicit
        if type(result) is not int or not 0 <= result < vocab_size:
            raise ValueError("invalid or missing codebook " + name + " token ID")
        return result

    if config is None and (
        type(eos) is not int or not 0 <= eos < vocab_size or vocab_size <= 1699
    ):
        return "{}"
    start = boundary("start", 1699 if config is None else None)
    end = boundary("end", eos)
    if start == end:
        raise ValueError("codebook start and end token IDs must differ")
    expression = re.escape(template).replace(re.escape("{value}"), r"[0-9]+")
    expression = expression.replace(re.escape("{level}"), r"(?P<level>[0-9]+)")
    pattern = re.compile(expression)
    valid_levels = {str(base + i) for i in range(levels)}
    tokens = {}
    ids = set()
    for symbol, token_id in vocab.items():
        match = pattern.fullmatch(symbol)
        if match is None:
            continue
        if "{level}" in template and match["level"] not in valid_levels:
            continue
        if (
            type(token_id) is not int
            or not 0 <= token_id < vocab_size
            or token_id in (start, end)
            or token_id in ids
        ):
            raise RuntimeError(
                "invalid C-token vocabulary entry"
                if config is None
                else "invalid or aliased SID vocabulary entry"
            )
        if config is not None and hasattr(raw, "encode"):
            if list(raw.encode(symbol, add_special_tokens=False)) != [token_id]:
                raise ValueError("SID symbol is not one tokenizer token: " + symbol)
        tokens[symbol] = token_id
        ids.add(token_id)
    if not tokens:
        if config is not None:
            raise ValueError("tokenizer has no symbols matching the configured codebook")
        return "{}"
    canonical = f"rtp-sid-mapping-v{1 if descriptor is None else 2}\n{vocab_size}\n{start}\n{end}\n"
    if descriptor is not None:
        canonical += f"symbol_template\n{template}\n{levels}\n{base}\n"
    canonical += "".join(
        f"{symbol}\t{token_id}\n" for symbol, token_id in sorted(tokens.items())
    )
    manifest = dict(
        mapping_fingerprint=hashlib.sha256(canonical.encode()).hexdigest(),
        vocab_size=vocab_size,
        start_token_id=start,
        end_token_id=end,
        tokens=tokens,
    )
    if descriptor is not None:
        manifest["codebook"] = descriptor
    return json.dumps(manifest)
