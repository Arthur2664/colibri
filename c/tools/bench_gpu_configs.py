#!/usr/bin/env python3
"""Repeatable local sweep of colibri's CPU / GPU-mirror / GPU CUDA_EXTEND
configs against a real model directory, via `coli run` with a short fixed
prompt.

Replaces the hand-orchestrated shell commands used to compare configs
(CPU baseline vs HIP mirror vs HIP CUDA_EXTEND=1 with a couple PIN_GB /
CUDA_EXPERT_GB splits): each config is run N times back to back, engine
stdout is parsed for the summary line

    --- \n<tokens> tokens in <secs>s (<tok/s> tok/s) | expert hit rate <pct>% | RSS <gb> GB

and the sweep reports median tok/s, median hit-rate, and median wall-clock
per config (median rather than mean: run-to-run variance from disk cache
state and the OS scheduler is large at these speeds, and a couple of runs
in a small N frequently sit far from the mean).

Usage:
    python3 tools/bench_gpu_configs.py --model /home/artur/models/GLM-5.2-colibri-int4-with-int8-mtp \\
        --stats /home/artur/models/glm52_stats.txt --repeats 3

    # dry run against the small deterministic fixture (no real weights needed):
    python3 tools/make_glm_bench_model.py --output /tmp/fixture --device cpu
    python3 tools/bench_gpu_configs.py --model /tmp/fixture --repeats 2 --ngen 8 \\
        --prompt "hello" --coli ./coli --configs cpu

Safety: this spawns full engine subprocesses with real RAM/VRAM budgets. If
another colibri instance (e.g. a live llama-swap-managed server) is already
running, a concurrent sweep against the real model can starve it. Use
--check-headroom (default on) to abort before launching if free RAM/VRAM
looks too tight for the requested CUDA_EXPERT_GB/PIN_GB, and --min-free-ram-gb
/ --min-free-vram-gb to tune the threshold.
"""
import argparse
import json
import os
import re
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

SUMMARY_RE = re.compile(
    r"(\d+) tokens in ([0-9.]+)s \(([0-9.]+) tok/s\) \| expert hit rate ([0-9.]+)% \| RSS ([0-9.]+) GB"
)


def free_ram_gb():
    total = free = avail = None
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("MemTotal:"):
                total = int(line.split()[1]) / 1e6
            elif line.startswith("MemFree:"):
                free = int(line.split()[1]) / 1e6
            elif line.startswith("MemAvailable:"):
                avail = int(line.split()[1]) / 1e6
    return avail if avail is not None else free, total


def free_vram_gb(gpu_index=0):
    """Best-effort: try rocm-smi first (AMD), then nvidia-smi. Returns None if
    neither is available -- callers should treat that as "unknown, proceed
    with caution" rather than a hard block."""
    try:
        out = subprocess.run(["rocm-smi", "--showmeminfo", "vram"], capture_output=True,
                              text=True, timeout=10).stdout
        total = used = None
        in_block = False
        for line in out.splitlines():
            if f"GPU[{gpu_index}]" in line:
                in_block = True
            if not in_block:
                continue
            if "Total Memory" in line and "Used" not in line:
                total = int(line.split(":")[-1].strip()) / 1e9
            elif "Total Used Memory" in line:
                used = int(line.split(":")[-1].strip()) / 1e9
                break
        if total is not None and used is not None:
            return total - used
    except Exception:
        pass
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits",
             "-i", str(gpu_index)], capture_output=True, text=True, timeout=10).stdout
        return float(out.strip().splitlines()[0]) / 1000
    except Exception:
        return None


def parse_summary(stdout):
    m = SUMMARY_RE.search(stdout)
    if not m:
        return None
    tokens, secs, toks, hit, rss = m.groups()
    return {"tokens": int(tokens), "seconds": float(secs), "tok_s": float(toks),
            "hit_pct": float(hit), "rss_gb": float(rss)}


CONFIGS = {
    # name: extra env vars beyond the shared base (SNAP/NGEN/prompt handled separately)
    "cpu": {},
    "gpu_mirror": {"COLI_CUDA": "1", "COLI_GPU": "0"},
    "gpu_extend_small": {"COLI_CUDA": "1", "COLI_GPU": "0", "CUDA_EXTEND": "1"},
    "gpu_extend_large": {"COLI_CUDA": "1", "COLI_GPU": "0", "CUDA_EXTEND": "1"},
}
# (pin_gb, cuda_expert_gb) per config that uses PIN; None means "no PIN env at all"
PIN_SPLITS = {
    "cpu": (8, None),
    "gpu_mirror": (8, 12),
    "gpu_extend_small": (4, 13),
    "gpu_extend_large": (8, 12),
}


def run_once(coli, model, stats, config_name, extra_env, pin_gb, cuda_expert_gb,
             prompt, ngen, draft, extra_args, timeout):
    # PIN/CUDA_EXTEND/CUDA_EXPERT_GB/DRAFT are plain env vars in colibri's own
    # protocol (env_for() in the `coli` wrapper only translates a handful of
    # --flags to env vars, and passes the rest of os.environ through
    # untouched) -- so the config sweep is expressed the same way the README
    # and the earlier hand-run commands express it: env vars around `coli run`.
    # Start from a stripped base (same keys benchmark_cuda_fixture.py clears)
    # so a stray exported COLI_CUDA=1 etc. in the parent shell can't silently
    # leak into a config that didn't ask for it (e.g. the "cpu" baseline).
    env = os.environ.copy()
    for key in ("COLI_CUDA", "COLI_GPU", "COLI_GPUS", "CUDA_EXPERT_GB", "CUDA_DENSE",
                "CUDA_EXTEND", "PIN", "PIN_GB", "STATS", "DRAFT", "TF", "REPLAY"):
        env.pop(key, None)
    env.update(extra_env)
    if stats and pin_gb:
        env["PIN"] = str(stats)
        env["PIN_GB"] = str(pin_gb)
    if cuda_expert_gb is not None:
        env["CUDA_EXPERT_GB"] = str(cuda_expert_gb)
    if draft is not None:
        env["DRAFT"] = str(draft)
    cmd = [sys.executable, str(coli), "run", "--model", str(model), "--ngen", str(ngen)]
    cmd += list(extra_args) + [prompt]
    t0 = time.time()
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=timeout)
    except subprocess.TimeoutExpired:
        return {"config": config_name, "ok": False, "error": f"timeout after {timeout}s",
                "wall_s": time.time() - t0}
    wall_s = time.time() - t0
    summary = parse_summary(proc.stdout)
    if summary is None:
        return {"config": config_name, "ok": False, "wall_s": wall_s,
                "error": "could not parse engine output",
                "stdout_tail": proc.stdout[-800:], "stderr_tail": proc.stderr[-800:]}
    summary.update({"config": config_name, "ok": True, "wall_s": wall_s})
    return summary


def median_or_none(values):
    return statistics.median(values) if values else None


def sweep(args):
    model = Path(args.model)
    if not model.exists():
        sys.exit(f"model directory not found: {model}")
    coli = Path(args.coli)
    if not coli.exists():
        sys.exit(f"coli wrapper not found: {coli}")
    glm_bin = coli.parent / "glm"
    if not glm_bin.exists():
        sys.exit(f"engine binary not found: {glm_bin} (build it first, e.g. make HIP=1 HIP_ARCH=gfx1030 glm)")

    configs = args.configs or list(CONFIGS.keys())
    unknown = set(configs) - set(CONFIGS)
    if unknown:
        sys.exit(f"unknown config(s): {sorted(unknown)}; choose from {sorted(CONFIGS)}")

    if args.check_headroom:
        avail_ram, total_ram = free_ram_gb()
        max_expert_gb = max((PIN_SPLITS[c][1] or 0) for c in configs)
        needs_gpu = any(CONFIGS[c].get("COLI_CUDA") for c in configs)
        problems = []
        if avail_ram is not None and avail_ram < args.min_free_ram_gb:
            problems.append(f"only {avail_ram:.1f} GB RAM available (< --min-free-ram-gb {args.min_free_ram_gb})")
        if needs_gpu:
            vram = free_vram_gb(args.gpu)
            if vram is not None and vram < max(args.min_free_vram_gb, max_expert_gb):
                problems.append(f"only {vram:.1f} GB VRAM free on GPU {args.gpu} "
                                 f"(< requested CUDA_EXPERT_GB up to {max_expert_gb} GB)")
        if problems:
            print("REFUSING TO RUN — insufficient headroom for a safe sweep:", file=sys.stderr)
            for p in problems:
                print(f"  - {p}", file=sys.stderr)
            print("Another colibri instance (e.g. a live llama-swap-managed server) may be "
                  "running. Stop it first, lower --min-free-*-gb, or pass --check-headroom=0 "
                  "to override (not recommended on a shared machine).", file=sys.stderr)
            sys.exit(2)

    results = []
    for config_name in configs:
        pin_gb, cuda_expert_gb = PIN_SPLITS[config_name]
        applied_pin_gb = pin_gb if args.stats else None   # PIN only actually applies with --stats
        print(f"\n=== {config_name} (PIN_GB={applied_pin_gb} CUDA_EXPERT_GB={cuda_expert_gb}) "
              f"x{args.repeats} runs ===", flush=True)
        runs = []
        for i in range(args.repeats):
            r = run_once(coli, model, args.stats, config_name, CONFIGS[config_name],
                         pin_gb, cuda_expert_gb, args.prompt, args.ngen, args.draft,
                         args.extra_arg, args.timeout)
            runs.append(r)
            if r["ok"]:
                print(f"  run {i+1}/{args.repeats}: {r['tok_s']:.3f} tok/s | "
                      f"hit {r['hit_pct']:.1f}% | wall {r['wall_s']:.1f}s", flush=True)
            else:
                print(f"  run {i+1}/{args.repeats}: FAILED ({r.get('error')})", flush=True)
        ok_runs = [r for r in runs if r["ok"]]
        results.append({
            "config": config_name, "pin_gb": applied_pin_gb, "cuda_expert_gb": cuda_expert_gb,
            "runs": runs,
            "median_tok_s": median_or_none([r["tok_s"] for r in ok_runs]),
            "median_hit_pct": median_or_none([r["hit_pct"] for r in ok_runs]),
            "median_wall_s": median_or_none([r["wall_s"] for r in ok_runs]),
            "n_ok": len(ok_runs), "n_total": len(runs),
        })

    print("\n" + "=" * 78)
    print(f"{'config':<18} {'PIN_GB':>7} {'EXPERT_GB':>10} {'median tok/s':>13} "
          f"{'median hit%':>12} {'median wall_s':>14} {'ok':>6}")
    print("-" * 78)
    def fmt(v, spec="{:.3f}"):
        return spec.format(v) if v is not None else "n/a"
    for r in results:
        ok_ratio = f"{r['n_ok']}/{r['n_total']}"
        print(f"{r['config']:<18} {str(r['pin_gb']):>7} {str(r['cuda_expert_gb']):>10} "
              f"{fmt(r['median_tok_s']):>13} {fmt(r['median_hit_pct'], '{:.1f}'):>12} "
              f"{fmt(r['median_wall_s'], '{:.1f}'):>14} {ok_ratio:>6}")
    print("=" * 78)

    if args.json_out:
        Path(args.json_out).write_text(json.dumps(results, indent=2))
        print(f"\nfull results written to {args.json_out}")
    return results


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="SNAP model directory")
    ap.add_argument("--coli", default="./coli", help="path to the coli CLI wrapper (glm must sit next to it)")
    ap.add_argument("--stats", default=None, help="usage histogram (STATS output) to PIN from")
    ap.add_argument("--configs", nargs="*", default=None,
                     help=f"subset of {sorted(CONFIGS)} to run (default: all)")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--prompt", default="Explain how mixture-of-experts offloading works in one paragraph.")
    ap.add_argument("--ngen", type=int, default=8)
    ap.add_argument("--draft", default=None, help="DRAFT=n override, e.g. 0 to isolate cache "
                     "capacity gains from MTP speculative-decode acceptance noise")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--timeout", type=float, default=1800,
                     help="per-run wall-clock timeout in seconds (this model is slow: default 30 min)")
    ap.add_argument("--extra-arg", nargs="*", default=[],
                     help="extra positional args appended to the engine invocation")
    ap.add_argument("--json-out", default=None)
    ap.add_argument("--check-headroom", type=int, default=1,
                     help="1 (default) refuses to run if free RAM/VRAM looks unsafe for a "
                          "concurrent live instance; 0 disables the check")
    ap.add_argument("--min-free-ram-gb", type=float, default=6.0)
    ap.add_argument("--min-free-vram-gb", type=float, default=2.0)
    args = ap.parse_args()
    sweep(args)


if __name__ == "__main__":
    main()
