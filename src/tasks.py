"""
tasks.py  —  dataset loaders + prompt templates for the scoped tasks.

Public benchmarks only (see licenses below). Each loader returns a list of
{"text": str, "label": str} dicts, stratified-sampled to config sample_size.

Licenses (verify before publishing):
  - MasakhaNEWS  : CC BY 4.0 / Apache-2.0 (masakhane-io) — confirm per release
  - AfriSenti    : CC BY 4.0 (afrisenti-semeval)
"""
from __future__ import annotations
import os
import random
import time
import urllib.request
from collections import defaultdict


def cached_download(url, cache_dir="data"):
    """Fetch a (small) file to a local cache with retries — resilient to this network's transient
    drops. Returns the local path; re-uses the cached copy on subsequent runs."""
    os.makedirs(cache_dir, exist_ok=True)
    path = os.path.join(cache_dir, url.rstrip("/").split("/")[-1])
    if os.path.exists(path) and os.path.getsize(path) > 0:
        return path
    last = None
    for attempt in range(10):
        try:
            urllib.request.urlretrieve(url, path + ".part")
            if os.path.getsize(path + ".part") > 0:
                os.replace(path + ".part", path)
                return path
        except Exception as e:
            last = e
            time.sleep(2)
    raise RuntimeError(f"failed to fetch {url} after 10 attempts: {last}")


def stratified_sample(rows, label_key, n, seed):
    """Equal-ish allocation across labels (avoids CRAFT's int-floor under-sampling).
    NOTE: deliberately equal-per-class, not proportional, so rare classes aren't starved."""
    by_label = defaultdict(list)
    for r in rows:
        by_label[r[label_key]].append(r)
    rng = random.Random(seed)
    per = max(1, n // max(len(by_label), 1))
    out = []
    for label, items in by_label.items():
        rng.shuffle(items)
        out.extend(items[:per])
    rng.shuffle(out)
    return out


def load_masakhanews(cfg_task, language, seed):
    """Topic classification (8 labels) — the Amharic analogue of Banking77."""
    from datasets import load_dataset
    config = cfg_task["amharic_config"] if language == "amharic" else cfg_task["english_config"]
    ds = load_dataset(cfg_task["hf_dataset"], config, split=cfg_task.get("split", "test"))
    rows = [{"text": r[cfg_task["text_field"]], "label": str(r[cfg_task["label_field"]])} for r in ds]
    return stratified_sample(rows, "label", cfg_task["sample_size"], seed)


# tweet_eval sentiment uses int labels; map to AfriSenti's string labels so the two are comparable.
_TWEETEVAL_SENTIMENT = {0: "negative", 1: "neutral", 2: "positive"}


def load_afrisenti(cfg_task, language, seed):
    """Sentiment (positive/negative/neutral). Amharic = AfriSenti(am) TSV from the SemEval-2023
    GitHub (the HF repo is a legacy script, unsupported on datasets>=3); English comparator =
    tweet_eval(sentiment), same domain + 3 classes."""
    split = cfg_task.get("split", "test")
    if language == "amharic":
        import pandas as pd
        df = pd.read_csv(cached_download(cfg_task["amharic_url"].format(split=split)), sep="\t")
        rows = [{"text": r[cfg_task["text_field"]], "label": str(r[cfg_task["label_field"]])}
                for _, r in df.iterrows()]
    else:  # english
        from datasets import load_dataset
        ds = load_dataset(cfg_task["english_dataset"], cfg_task["english_config"], split=split)
        rows = [{"text": r["text"], "label": _TWEETEVAL_SENTIMENT[r["label"]]} for r in ds]
    return stratified_sample(rows, "label", cfg_task["sample_size"], seed)


LOADERS = {"masakhanews": load_masakhanews, "afrisenti": load_afrisenti}


# --- Prompt templates (kept identical across languages; instruction in English so the
#     variable under test is the *input* script, not the prompt language) ---
PROMPTS = {
    "masakhanews": (
        "Classify the news text into exactly one category from: {labels}.\n"
        "Return only the category, nothing else.\n\nText: {text}\nCategory:"
    ),
    "afrisenti": (
        "Classify the sentiment of the text as exactly one of: {labels}.\n"
        "Return only the label, nothing else.\n\nText: {text}\nSentiment:"
    ),
}


def build_prompt(task, text, labels):
    return PROMPTS[task].format(labels=", ".join(labels), text=text)
