"""
tokenizer_fertility.py  —  ✅ RUNNABLE NOW (no GPU, no inference)

Computes **tokenizer fertility** = tokens-per-word for Amharic (Ge'ez script) vs English,
for each model's tokenizer. Fertility is the mechanism we hypothesise drives Amharic's
quantization sensitivity (higher fertility -> smaller effective context, more to lose under
compression). This script gives you your FIRST result and FIRST figure for the paper.

Usage:
    python src/tokenizer_fertility.py --config config.yaml
Output:
    results/tokenizer_fertility.csv   + results/tokenizer_fertility.png
"""
import argparse
import csv
import os
import statistics
from pathlib import Path

import yaml

# A small built-in parallel sample so the script runs with zero setup.
# TODO(mati): replace/extend with sentences sampled from MasakhaNEWS-amh + an English match,
# so fertility is measured on the SAME domain you evaluate on.
AMHARIC_SAMPLE = [
    "ባንኩ አዲስ የቁጠባ ሂሳብ ለመክፈት የሚያስፈልጉ ሰነዶችን ዘርዝሯል።",
    "ደንበኞች በሞባይል መተግበሪያው አማካኝነት ገንዘብ ማስተላለፍ ይችላሉ።",
    "የብሔራዊ ባንክ መመሪያ መሠረት የውጭ ምንዛሪ ተመን በየቀኑ ይዘመናል።",
    "ጤና ሚኒስቴር አዲስ የክትባት ዘመቻ መጀመሩን አስታወቀ።",
    "የእግር ኳስ ቡድኑ በመጨረሻው ጨዋታ አሸንፎ ዋንጫውን አነሳ።",
]
ENGLISH_SAMPLE = [
    "The bank listed the documents required to open a new savings account.",
    "Customers can transfer money through the mobile application.",
    "Per the national bank directive, the exchange rate is updated daily.",
    "The Ministry of Health announced the start of a new vaccination campaign.",
    "The football team won the final match and lifted the trophy.",
]


# Ungated mirrors for gated tokenizers — the tokenizer is identical, just not access-gated.
# Tokenizer files are a few MB (download fine on flaky links where the GB weight files stall).
HF_MIRRORS = {
    "meta-llama/Llama-3.2-1B-Instruct": "unsloth/Llama-3.2-1B-Instruct",
    "meta-llama/Llama-3.2-3B-Instruct": "unsloth/Llama-3.2-3B-Instruct",
    "google/gemma-2-2b-it": "unsloth/gemma-2-2b-it",
}


def load_tokenizer(hf_id):
    """Load a tokenizer, falling back to an ungated mirror if the canonical repo is gated."""
    from transformers import AutoTokenizer
    try:
        return AutoTokenizer.from_pretrained(hf_id)
    except Exception:
        mirror = HF_MIRRORS.get(hf_id)
        if not mirror:
            raise
        print(f"    (gated {hf_id} -> ungated mirror {mirror})")
        return AutoTokenizer.from_pretrained(mirror)


def word_count(text: str) -> int:
    # Whitespace word count. Amharic uses spaces between words; the Ethiopic word-separator
    # (U+1361 ፡) is largely replaced by space in modern text, but split on it too to be safe.
    return len([w for w in text.replace("፡", " ").split() if w.strip()])


def fertility_for_tokenizer(tok, sentences) -> float:
    """Mean tokens-per-word across sentences (excludes special tokens)."""
    ratios = []
    for s in sentences:
        n_tokens = len(tok.encode(s, add_special_tokens=False))
        n_words = max(word_count(s), 1)
        ratios.append(n_tokens / n_words)
    return statistics.mean(ratios)


def load_real_samples(cfg, n=100):
    """Paper-grade: real MasakhaNEWS headline_text for amh & eng (same source, paired)."""
    from datasets import load_dataset
    t = cfg["tasks"]["masakhanews"]
    amh = load_dataset(t["hf_dataset"], t["amharic_config"], split=t.get("split", "test"))
    eng = load_dataset(t["hf_dataset"], t["english_config"], split=t.get("split", "test"))
    f = t["text_field"]
    return ([r[f] for r in amh][:n], [r[f] for r in eng][:n])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--out", default="results")
    ap.add_argument("--real-data", action="store_true",
                    help="use real MasakhaNEWS sentences (downloads dataset) instead of the built-in stub")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config))
    Path(args.out).mkdir(parents=True, exist_ok=True)

    global AMHARIC_SAMPLE, ENGLISH_SAMPLE
    if args.real_data:
        print("loading real MasakhaNEWS samples (amh + eng)...")
        AMHARIC_SAMPLE, ENGLISH_SAMPLE = load_real_samples(cfg)
        print(f"  amh={len(AMHARIC_SAMPLE)} eng={len(ENGLISH_SAMPLE)} sentences")

    try:
        import transformers  # noqa: F401  (ensure installed; load_tokenizer imports AutoTokenizer)
    except ImportError:
        raise SystemExit("pip install -r requirements.txt first (transformers needed).")

    rows = []
    for m in cfg["models"]:
        try:
            tok = load_tokenizer(m["hf"])
        except Exception as e:  # truly unavailable (no mirror): skip, don't crash the sweep
            print(f"  ! skip {m['name']}: {str(e)[:80]}")
            continue
        f_amh = fertility_for_tokenizer(tok, AMHARIC_SAMPLE)
        f_eng = fertility_for_tokenizer(tok, ENGLISH_SAMPLE)
        ratio = f_amh / f_eng if f_eng else float("nan")
        rows.append(
            dict(model=m["name"], vocab_size=tok.vocab_size,
                 fertility_amharic=round(f_amh, 3), fertility_english=round(f_eng, 3),
                 amh_over_eng=round(ratio, 2))
        )
        print(f"  {m['name']:18s}  amh={f_amh:5.2f}  eng={f_eng:5.2f}  ratio={ratio:4.2f}x")

    csv_path = os.path.join(args.out, "tokenizer_fertility.csv")
    with open(csv_path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    print(f"\nwrote {csv_path}")

    # --- figure ---
    try:
        import matplotlib.pyplot as plt
        names = [r["model"] for r in rows]
        plt.figure(figsize=(9, 4))
        plt.bar(range(len(names)), [r["amh_over_eng"] for r in rows])
        plt.axhline(1.0, ls="--", lw=1)
        plt.xticks(range(len(names)), names, rotation=45, ha="right")
        plt.ylabel("Amharic / English fertility")
        plt.title("Tokenizer fertility penalty for Amharic (Ge'ez) vs English")
        plt.tight_layout()
        fig_path = os.path.join(args.out, "tokenizer_fertility.png")
        plt.savefig(fig_path, dpi=150)
        print(f"wrote {fig_path}")
    except Exception as e:
        print(f"  (figure skipped: {e})")


if __name__ == "__main__":
    main()
