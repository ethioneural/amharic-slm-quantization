"""
run_eval.py  —  the eval loop. Resumable, append-only CSV per (model, precision, task, lang, run).
Mirrors CRAFT's resume pattern (skip rows already written) so long sweeps survive interruption.

Usage:
    python src/run_eval.py --config config.yaml --task masakhanews --backend bitsandbytes
"""
from __future__ import annotations
import argparse
import csv
import os
from pathlib import Path

import yaml

from tasks import LOADERS, build_prompt
from inference import BACKENDS


def normalize(pred: str, labels) -> str:
    """Map a free-text model answer to one of the gold labels (case/substring tolerant)."""
    p = pred.strip().lower()
    for lab in labels:
        if p == lab.lower():
            return lab
    for lab in labels:                       # fallback: substring match
        if lab.lower() in p:
            return lab
    return pred.strip()[:40]                  # unmatched → keep raw (counts as wrong, but logged)


def run_cell(cfg, task, backend, model_cfg, precision, language, run_idx, out_dir):
    loader = LOADERS[task]
    samples = loader(cfg["tasks"][task], language, cfg["seed"])
    labels = sorted({s["label"] for s in samples})

    out_csv = Path(out_dir) / f"{model_cfg['name']}__{precision}__{task}__{language}__run{run_idx}.csv"
    done = 0
    if out_csv.exists():
        done = sum(1 for _ in open(out_csv)) - 1                 # minus header
        if done >= len(samples):
            print(f"  ✓ done {out_csv.name}"); return

    load_fn, gen_fn = BACKENDS[backend]
    handle = load_fn(model_cfg, precision)

    write_header = not out_csv.exists()
    with open(out_csv, "a", newline="") as fh:
        w = csv.writer(fh)
        if write_header:
            w.writerow(["idx", "text", "gold", "pred_raw", "pred", "correct",
                        "prompt_tokens", "eval_tokens", "latency_s", "vram_mb"])
        for i, s in enumerate(samples):
            if i < done:
                continue
            prompt = build_prompt(task, s["text"], labels)
            raw, meta = gen_fn(handle, prompt, cfg["max_new_tokens"], cfg["temperature"])
            pred = normalize(raw, labels)
            w.writerow([i, s["text"][:120], s["label"], raw[:60], pred, int(pred == s["label"]),
                        meta["prompt_tokens"], meta["eval_tokens"], meta["latency_s"], meta["vram_mb"]])
            fh.flush()
    print(f"  wrote {out_csv.name}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--task", required=True)
    ap.add_argument("--backend", choices=list(BACKENDS), default="bitsandbytes")
    ap.add_argument("--out", default="results")
    ap.add_argument("--runs", type=int, default=None,
                    help="override cfg['runs'] (e.g. 1 — decoding is deterministic at temp 0)")
    ap.add_argument("--models", default=None,
                    help="comma-separated model names to include (default all) — e.g. for the "
                         "bitsandbytes arm, restrict to models whose HF weights are downloaded")
    ap.add_argument("--precisions", default=None,
                    help="comma-separated precisions to include (default all for the backend) — "
                         "e.g. 'nf4' to skip fp16, which CPU-offloads for >1B models on 4GB")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config))
    os.makedirs(args.out, exist_ok=True)
    precisions = cfg["precisions"][args.backend]
    if args.precisions:
        precisions = [p for p in precisions if p in set(args.precisions.split(","))]
    n_runs = args.runs if args.runs is not None else cfg["runs"]
    only = set(args.models.split(",")) if args.models else None

    for model_cfg in cfg["models"]:
        if only and model_cfg["name"] not in only:
            continue
        for precision in precisions:
            for language in cfg["languages"]:
                for run_idx in range(1, n_runs + 1):
                    print(f"[{model_cfg['name']} | {precision} | {args.task} | {language} | run{run_idx}]")
                    try:
                        run_cell(cfg, args.task, args.backend, model_cfg, precision,
                                 language, run_idx, args.out)
                    except Exception as e:
                        print(f"  ! failed: {e}")   # log + continue; don't abort the sweep


if __name__ == "__main__":
    main()
