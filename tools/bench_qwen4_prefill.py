#!/usr/bin/env python3
"""Time fixed, cold Qwen4 prompts with TensorFold's OpenAI stream collector."""

import argparse
import hashlib
import json
import re
import statistics
import sys
import urllib.request
from pathlib import Path


MODEL = "qwen4-ultra"
OUTPUT_TOKENS = 4
MIN_REPEATS = 6
MATCH_FIELDS = ("prompt_sha256", "token_sha256", "output_sha256", "finish_reasons", "tokens")


def tokenize(base, text):
    request = urllib.request.Request(
        base + "/v1/tokenize",
        json.dumps({"model": MODEL, "prompt": text}).encode(),
        {"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=30) as reply:
        return json.load(reply)["tokens"]


def measure(args):
    sys.path.insert(0, str(args.repo / "tools"))
    from bench_openai import stream

    text = "\n".join((args.repo / name).read_text() for name in ("README.md", "RUNBOOK.md"))
    tokens = tokenize(args.url, text)
    if len(tokens) < max(args.prompt_tokens):
        raise SystemExit("The corpus has too few tokens for the requested prefill size.")
    with args.output.open("x", encoding="utf-8") as sink:
        for size in args.prompt_tokens:
            samples = []
            for repetition in range(args.repeats + 1):
                offset = 0 if repetition == 0 else (repetition - 1) * 317
                offset %= len(tokens) - size + 1
                prompt = tokens[offset:offset + size]
                result = stream(
                    args.url, MODEL, {"kind": "completion", "prompt": prompt}, OUTPUT_TOKENS, 0, 1234
                )
                fields = ("complete", "prompt_tokens", "cached_tokens", "tokens", "token_sha256",
                          "finish_reasons", "first_output_s", "output_sha256")
                row = {field: result[field] for field in fields}
                row.update(
                    repetition=repetition,
                    warmup=repetition == 0,
                    prompt_sha256=hashlib.sha256(json.dumps(prompt).encode()).hexdigest(),
                )
                sink.write(json.dumps(row) + "\n")
                sink.flush()
                if row["prompt_tokens"] != size or not valid(row):
                    raise SystemExit(f"Unverified prefill sample at {size} tokens, repetition {repetition}.")
                if repetition:
                    samples.append(row["first_output_s"])
                print(f"{size} prompt tokens, repetition {repetition}: {row['first_output_s']:.3f}s", flush=True)
            print(f"{size} prompt tokens, median {statistics.median(samples):.3f}s", flush=True)


def valid(row):
    return (row["complete"] is True and row["cached_tokens"] == 0 and row["tokens"] == OUTPUT_TOKENS
            and row["finish_reasons"] == ["length"] and (row["first_output_s"] or 0) > 0
            and all(isinstance(row[key], str) and re.fullmatch("[0-9a-f]{64}", row[key])
                    for key in MATCH_FIELDS[:3]))


def load(path):
    samples = {}
    with path.open(encoding="utf-8") as source:
        for line in source:
            row = json.loads(line)
            if row["warmup"]:
                continue
            key = row["prompt_tokens"], row["repetition"]
            if key in samples or not valid(row):
                raise SystemExit(f"Duplicate or invalid prefill sample {key} in {path.name}.")
            samples[key] = row
    sizes = {size for size, _ in samples}
    if not sizes or any(sum(key[0] == size for key in samples) < MIN_REPEATS for size in sizes):
        raise SystemExit(f"Incomplete prefill samples in {path.name}.")
    return samples


def compare(paths):
    before, candidate, after = map(load, paths)
    if before.keys() != candidate.keys() or before.keys() != after.keys():
        raise SystemExit("Prefill sample sets differ.")
    for key in before:
        fingerprints = [tuple(row[key][field] for field in MATCH_FIELDS) for row in (before, candidate, after)]
        if fingerprints[0] != fingerprints[1] or fingerprints[0] != fingerprints[2]:
            raise SystemExit(f"Prefill tokens, prompt, or finish reason differ at {key}.")
    for size in sorted({size for size, _ in before}):
        a1, b, a2 = (statistics.median(row["first_output_s"] for (n, _), row in arm.items() if n == size)
                     for arm in (before, candidate, after))
        control = statistics.mean((a1, a2))
        print(json.dumps({"prompt_tokens": size, "control_before_s": a1, "candidate_s": b,
                          "control_after_s": a2, "ttft_reduction_percent": 100 * (control - b) / control,
                          "control_drift_percent": 100 * abs(a1 - a2) / control, "token_exact": True}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path)
    parser.add_argument("--url")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--prompt-tokens", nargs="+", type=int, default=[512, 2048])
    parser.add_argument("--repeats", type=int, default=MIN_REPEATS)
    parser.add_argument("--compare", nargs=3, type=Path, metavar=("BEFORE", "CANDIDATE", "AFTER"))
    args = parser.parse_args()
    if args.compare:
        compare(args.compare)
        return
    if not (args.repo and args.url and args.output):
        parser.error("Measuring requires --repo, --url and --output.")
    if min(args.prompt_tokens) < 1 or args.repeats < MIN_REPEATS:
        parser.error(f"Use positive prompt sizes and at least {MIN_REPEATS} repeats.")
    measure(args)


if __name__ == "__main__":
    main()
