"""Prepare auditable real-request workloads for GLM5.4 performance runs.

Raw production requests remain external to the repository. Length normalization
repeats existing context inside the first message; the original suffix and
request provenance are retained. This is a derived load, not an untouched replay.
"""

import argparse
import hashlib
import io
import json
from pathlib import Path


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def normalize_prompt(prompt, context, tokenizer, length, namespace):
    if not prompt or not context or length <= 0:
        raise ValueError("require nonempty prompt/context and positive length")
    head, sep, tail = prompt.partition("\n")
    if not sep:
        raise ValueError("expected a rendered chat prompt with a message boundary")
    prefix = head + sep + f"[Benchmark context {namespace}]\n"
    suffix = "\n" + tail
    encode = lambda text: tokenizer.encode(text, add_special_tokens=False)
    base = len(encode(prefix + suffix))
    if base > length:
        raise ValueError("normalization does not truncate the original request")
    context_ids = encode(context)
    if not context_ids:
        raise ValueError("empty context tokens")
    count = length - base
    seen = set()
    for _ in range(32):
        if count < 0 or count in seen:
            break
        seen.add(count)
        repeated = (context_ids * ((count + len(context_ids) - 1) // len(context_ids)))[
            :count
        ]
        filler = tokenizer.decode(
            repeated, skip_special_tokens=False, clean_up_tokenization_spaces=False
        )
        text = prefix + filler + suffix
        ids = encode(text)
        if len(ids) == length:
            if tokenizer.encode(text) != ids:
                raise ValueError("native tokenizer adds unexpected special tokens")
            return text, ids
        count += length - len(ids)
    # Decoding a partial UTF-8 token can replace its bytes, making the token
    # correction oscillate. Reserve a short ASCII pad and verify the complete
    # rendered prompt instead of trusting decode/encode round trips.
    count = max(0, min(seen) - 256)
    repeated = (context_ids * ((count + len(context_ids) - 1) // len(context_ids)))[
        :count
    ]
    filler = tokenizer.decode(
        repeated, skip_special_tokens=False, clean_up_tokenization_spaces=False
    )
    candidate = prefix + filler + "\n" + suffix
    gap = length - len(encode(candidate))
    for padding in range(max(0, gap - 16), max(0, gap + 17)):
        text = prefix + filler + "\n" + " x" * padding + suffix
        ids = encode(text)
        if len(ids) == length and tokenizer.encode(text) == ids:
            return text, ids
    # Some tokenizers encode " x" as more than one token. Estimate the pad
    # from measured lengths, then check a small neighborhood; never assume
    # that one repeated string corresponds to one token.
    for unit in ("x", " x", "."):
        unit_cost = max(1, len(encode(candidate + unit * 32)) - len(encode(candidate)))
        estimate = max(0, round(gap * 32 / unit_cost))
        for padding in range(max(0, estimate - 32), estimate + 33):
            text = prefix + filler + "\n" + unit * padding + suffix
            ids = encode(text)
            if len(ids) == length and tokenizer.encode(text) == ids:
                return text, ids
    raise ValueError("could not normalize exactly without changing the original suffix")


def prepare(paths, tokenizer, length, prefix_tokens, output):
    if prefix_tokens % 512:
        raise ValueError("prefix must align to a CP8 stripe of 64-token pages")
    if not 0 < prefix_tokens < length:
        raise ValueError("prefix length must be strictly between zero and input length")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    sources, records, seen = [], [], set()
    for path in map(Path, paths):
        snapshot = path.read_bytes()
        digest = hashlib.sha256(snapshot).hexdigest()
        sources.append({"path": str(path), "sha256": digest})
        # Parse the exact bytes whose digest is recorded, even if the source
        # is appended to or replaced while the workload is being prepared.
        with io.StringIO(snapshot.decode("utf-8")) as source:
            for line_number, line in enumerate(source, 1):
                row = json.loads(line)
                prompt = row["prompt"]
                digest_prompt = hashlib.sha256(prompt.encode()).hexdigest()
                if digest_prompt in seen:
                    continue
                seen.add(digest_prompt)
                original_ids = tokenizer.encode(prompt, add_special_tokens=False)
                # The current model tokenizer is authoritative; record any change.
                messages = row["source_request"]["messages"]
                candidates = [
                    m["content"]
                    for m in messages[:-1]
                    if isinstance(m.get("content"), str)
                ]
                if not candidates:
                    candidates = [
                        m["content"]
                        for m in messages
                        if isinstance(m.get("content"), str)
                    ]
                context = max(candidates, key=len)
                text, ids = normalize_prompt(
                    prompt, context, tokenizer, length, digest_prompt[:16]
                )
                # A UTF-8 character may span multiple tokens. Complete that
                # character in the warm-up request, while staying inside the
                # same partial 64-token block. With one warm-up output token,
                # the number of reusable complete blocks remains unchanged.
                for warmup_tokens in range(
                    prefix_tokens, min(length, prefix_tokens + 63)
                ):
                    prefix = tokenizer.decode(
                        ids[:warmup_tokens],
                        skip_special_tokens=False,
                        clean_up_tokenization_spaces=False,
                    )
                    if (
                        tokenizer.encode(prefix, add_special_tokens=False)
                        == ids[:warmup_tokens]
                    ):
                        break
                else:
                    raise ValueError(
                        f"prefix boundary cannot round-trip in the partial block: {path.name}:{line_number}"
                    )
                record = {
                    "id": digest_prompt,
                    "source_file_sha256": digest,
                    "source_line": line_number,
                    "original_tokens": len(original_ids),
                    "source_token_ids_match": original_ids == row["input_ids"],
                    "input_tokens": len(ids),
                    "prefix_tokens": prefix_tokens,
                    "warmup_input_tokens": warmup_tokens,
                    "prompt": text,
                    "prefix": prefix,
                    "input_ids_sha256": hashlib.sha256(
                        json.dumps(ids, separators=(",", ":")).encode()
                    ).hexdigest(),
                    "original_suffix_preserved": text.endswith(
                        "\n" + prompt.partition("\n")[2]
                    ),
                }
                records.append(record)
    if not records:
        raise ValueError("no usable real requests")
    target = output / "requests.jsonl"
    with target.open("w") as stream:
        for row in records:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    manifest = {
        "sources": sources,
        "count": len(records),
        "input_tokens": length,
        "prefix_tokens": prefix_tokens,
        "target_cache_hit_ratio": prefix_tokens / length,
        "warmup_max_new_tokens": 1,
        "cache_page_tokens": 64,
        "cache_hit_ratio_requires_runtime_verification": True,
        "transform": "repeat source context and optional ASCII padding inside first message; preserve original suffix",
        "requests_sha256": sha256(target),
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, action="append", required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--input-tokens", type=int, default=102400)
    parser.add_argument("--prefix-tokens", type=int, default=97280)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    print(
        json.dumps(
            prepare(
                args.dataset,
                tokenizer,
                args.input_tokens,
                args.prefix_tokens,
                args.output,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
