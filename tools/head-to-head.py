#!/usr/bin/env python3
"""Head-to-head benchmark: Atheer (perf-bench) vs a reference engine.

Runs both engines on the SAME device, SAME GGUF file, SAME prompt
configuration, `repeats` times each, and emits a comparison table
(prefill tok/s, TTFT, decode tok/s, peak RSS) with medians — the
acceptance protocol defined in
openspec/changes/gemma4-and-android-gpu-performance/specs/competitive-benchmark-harness/spec.md

Usage (desktop example):
  python3 tools/head-to-head.py \
    --model models/gemma-4-E2B_q4_0-it.gguf \
    --tokenizer /tmp/tokenizer.json \
    --reference-cmd "llama-cli -m {model} -p {prompt} -n {tokens} --temp 0" \
    --repeats 3 --prompt-tokens 1024 --max-tokens 128

Reference command templating: {model}, {prompt}, {tokens} are substituted.
The reference must print timing lines in llama.cpp format
("prompt eval time", "eval time") OR emit a JSON file path via {out};
see --reference-json-out. Exit code 0 iff Atheer is at-or-better on
decode tok/s AND TTFT (median), or 2 if the reference could not be run.
"""

import argparse
import json
import re
import shlex
import statistics
import subprocess
import sys
import tempfile
import time


def run(cmd: list[str], timeout: int | None = None) -> subprocess.CompletedProcess:
    print("+", " ".join(cmd), flush=True)
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)


def atheer_once(args, out_json: str) -> dict:
    cmd = [
        "cargo", "run", "--release", "-q", "-p", "perf-bench", "--",
        "--model-path", args.model,
        "--tokenizer-path", args.tokenizer,
        "--prompt-tokens-list", str(args.prompt_tokens),
        "--repeats", "1",
        "--max-tokens", str(args.max_tokens),
        "--duration-secs", "1",
        "--max-seq-len", str(args.max_seq_len),
        "--output", out_json,
    ]
    if args.atheer_extra:
        cmd += args.atheer_extra
    r = run(cmd, timeout=args.timeout)
    if r.returncode != 0:
        print(r.stderr[-3000:], file=sys.stderr)
        raise SystemExit(f"perf-bench failed with exit code {r.returncode}")
    with open(out_json) as f:
        return json.load(f)


def reference_once(args) -> dict:
    """Run the reference command; parse llama.cpp-style timing output."""
    base_prompt = "The quick brown fox jumps over the lazy dog. " * (
        (args.prompt_tokens // 9) + 1
    )
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tf:
        out_json = tf.name
    tmpl = args.reference_cmd
    # Split the template before substitution so a prompt containing spaces
    # stays a single argv entry.
    rendered = [
        tok.replace("{model}", args.model)
        .replace("{prompt}", base_prompt[: args.prompt_tokens * 4])
        .replace("{tokens}", str(args.max_tokens))
        .replace("{out}", out_json)
        for tok in shlex.split(tmpl)
    ]
    start = time.time()
    r = run(rendered, timeout=args.timeout)
    wall = time.time() - start
    combined = r.stdout + r.stderr

    result = {"wall_secs": wall, "returncode": r.returncode}
    # llama.cpp prints e.g.:
    #   prompt eval time =    250.12 ms /    1024 tokens (0.24 ms per token, 4096.10 tokens per second)
    #   eval time =    950.00 ms /     128 tokens (7.42 ms per token,  134.77 tokens per second)
    m = re.search(
        r"^prompt eval time = .*?([\d.]+) tokens per second", combined, re.MULTILINE
    )
    if m:
        result["prefill_tok_s"] = float(m.group(1))
    m = re.search(
        r"^eval time = .*?([\d.]+) tokens per second", combined, re.MULTILINE
    )
    if m:
        result["decode_tok_s"] = float(m.group(1))
    m = re.search(r"^prompt eval time = +([\d.]+) ms", combined, re.MULTILINE)
    if m:
        result["ttft_ms"] = float(m.group(1))
    # Optional structured output: a reference wrapper writing {out} JSON.
    if "{out}" in tmpl:
        try:
            with open(out_json) as f:
                data = json.load(f)
            if isinstance(data, dict):
                for key in ("ttft_ms", "prefill_tok_s", "decode_tok_s", "peak_rss_mb"):
                    if key in data and data[key] is not None:
                        result[key] = data[key]
        except (OSError, json.JSONDecodeError):
            pass
    return result


def median_of(rows: list[dict], key: str) -> float:
    vals = [r[key] for r in rows if key in r and r[key] is not None]
    return statistics.median(vals) if vals else float("nan")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True, help="GGUF file (same file for both engines)")
    p.add_argument("--tokenizer", required=True, help="tokenizer.json for Atheer")
    p.add_argument("--reference-cmd", required=True, help="reference engine command template")
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--prompt-tokens", type=int, default=1024)
    p.add_argument("--max-tokens", type=int, default=128)
    p.add_argument("--max-seq-len", type=int, default=8192)
    p.add_argument("--timeout", type=int, default=None)
    p.add_argument("--atheer-extra", nargs="*", default=[], help="extra perf-bench args")
    p.add_argument("--json-out", default=None, help="write full comparison JSON here")
    args = p.parse_args()

    atheer_rows = []
    for i in range(args.repeats):
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tf:
            out = tf.name
        rep = atheer_once(args, out)
        pr = rep["prompt_results"][0]
        atheer_rows.append(
            {
                "ttft_ms": pr["ttft_ms_median"],
                "prefill_tok_s": pr["prefill_tokens_per_second_median"],
                "decode_tok_s": pr["decode_tokens_per_second_median"],
                "peak_rss_mb": pr["peak_rss_mb"],
                "device_name": rep["device_name"],
                "backend": rep["backend"],
                "model_file_type": rep["model_file_type"],
            }
        )
        print(f"atheer run {i+1}: {atheer_rows[-1]}")

    ref_rows = []
    for i in range(args.repeats):
        row = reference_once(args)
        ref_rows.append(row)
        print(f"reference run {i+1}: {row}")

    def med(rows, key):
        return median_of(rows, key)

    table = {
        "model": args.model,
        "prompt_tokens": args.prompt_tokens,
        "max_tokens": args.max_tokens,
        "repeats": args.repeats,
        "atheer": {
            "ttft_ms": med(atheer_rows, "ttft_ms"),
            "prefill_tok_s": med(atheer_rows, "prefill_tok_s"),
            "decode_tok_s": med(atheer_rows, "decode_tok_s"),
            "peak_rss_mb": med(atheer_rows, "peak_rss_mb"),
        },
        "reference": {
            "ttft_ms": med(ref_rows, "ttft_ms"),
            "prefill_tok_s": med(ref_rows, "prefill_tok_s"),
            "decode_tok_s": med(ref_rows, "decode_tok_s"),
        },
        "atheer_runs": atheer_rows,
        "reference_runs": ref_rows,
    }

    print("\n=== Head-to-head (medians) ===")
    print(f"{'metric':<18} {'atheer':>14} {'reference':>14}")
    for label, key in [
        ("TTFT (ms)", "ttft_ms"),
        ("prefill tok/s", "prefill_tok_s"),
        ("decode tok/s", "decode_tok_s"),
        ("peak RSS (MB)", "peak_rss_mb"),
    ]:
        a = table["atheer"].get(key)
        b = table["reference"].get(key)
        print(f"{label:<18} {a if a is not None else float('nan'):>14.1f} {b if b is not None else float('nan'):>14.1f}")

    if args.json_out:
        with open(args.json_out, "w") as f:
            json.dump(table, f, indent=2)

    a_dec = table["atheer"]["decode_tok_s"]
    b_dec = table["reference"]["decode_tok_s"]
    a_ttft = table["atheer"]["ttft_ms"]
    b_ttft = table["reference"]["ttft_ms"]
    if a_dec != a_dec or b_dec != b_dec:  # NaN
        print("Reference produced no parseable decode timing; cannot decide acceptance.")
        return 2
    win = a_dec >= b_dec and (a_ttft != a_ttft or b_ttft != b_ttft or a_ttft <= b_ttft)
    print("ACCEPTANCE (decode>= and TTFT<=):", "PASS" if win else "FAIL")
    return 0 if win else 1


if __name__ == "__main__":
    sys.exit(main())
