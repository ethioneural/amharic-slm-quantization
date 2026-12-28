"""
inference.py  —  backend abstraction so the SAME eval loop runs two ways:

  backend="bitsandbytes" : controlled precision sweep (fp16/int8/nf4) on identical weights
                           — the clean scientific comparison.
  backend="ollama"       : deployment-realistic GGUF (q8_0/q4_K_M) via the Ollama HTTP API
                           — what practitioners actually run.

Each backend exposes: load(model_cfg, precision) -> handle ; generate(handle, prompt) -> (text, meta)
where meta = {prompt_tokens, eval_tokens, latency_s, vram_mb}.
"""
from __future__ import annotations
import time


# ---------------- bitsandbytes (HF transformers) ----------------
def load_bitsandbytes(model_cfg, precision):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    kwargs = {"device_map": "auto"}
    if precision == "fp16":
        kwargs["torch_dtype"] = torch.float16
    elif precision == "int8":
        kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
    elif precision == "nf4":
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True)
    else:
        raise ValueError(f"unknown bitsandbytes precision: {precision}")

    tok = AutoTokenizer.from_pretrained(model_cfg["hf"])
    model = AutoModelForCausalLM.from_pretrained(model_cfg["hf"], **kwargs)
    return {"tok": tok, "model": model}


def generate_bitsandbytes(handle, prompt, max_new_tokens=16, temperature=0.0):
    import torch
    tok, model = handle["tok"], handle["model"]
    msgs = [{"role": "user", "content": prompt}]
    # transformers>=5 returns a BatchEncoding (dict), not a bare tensor → request a dict and splat it.
    inputs = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt",
                                     return_dict=True).to(model.device)
    n_prompt = inputs["input_ids"].shape[1]
    torch.cuda.reset_peak_memory_stats() if torch.cuda.is_available() else None
    t0 = time.time()
    out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=temperature > 0,
                         temperature=max(temperature, 1e-5), pad_token_id=tok.eos_token_id)
    latency = time.time() - t0
    gen = out[0][n_prompt:]
    text = tok.decode(gen, skip_special_tokens=True).strip()
    vram = (torch.cuda.max_memory_allocated() / 1e6) if torch.cuda.is_available() else 0
    return text, {"prompt_tokens": int(n_prompt), "eval_tokens": int(gen.shape[0]),
                  "latency_s": round(latency, 3), "vram_mb": round(vram, 1)}


# ---------------- Ollama (GGUF, host HTTP) ----------------
OLLAMA_URL = "http://localhost:11434"
DEFAULT_QUANT = "q4_K_M"      # Ollama's default quant for the qwen2.5/llama3.2 families
_LOCAL_TAGS = None


def _local_ollama_tags():
    """Tags actually present on the host (queried once). Lets us resolve a config precision
    to a real pulled tag and skip — with a clear message — precisions that aren't available."""
    global _LOCAL_TAGS
    if _LOCAL_TAGS is None:
        import requests
        r = requests.get(f"{OLLAMA_URL}/api/tags", timeout=10)
        r.raise_for_status()
        _LOCAL_TAGS = {m["name"] for m in r.json().get("models", [])}
    return _LOCAL_TAGS


def load_ollama(model_cfg, precision):
    """Resolve (ollama base, precision) -> a tag that exists locally. The bare base tag is
    Ollama's default quant (q4_K_M); explicit precisions use the `-[instruct-]<quant>` suffix."""
    base = model_cfg["ollama"]
    if precision in ("default", None):
        candidates = [base]
    else:
        candidates = [f"{base}-{precision}", f"{base}-instruct-{precision}"]
        if precision == DEFAULT_QUANT:
            candidates.insert(0, base)            # bare tag == default quant
    tags = _local_ollama_tags()
    for t in candidates:
        if t in tags:
            return {"tag": t}
    raise FileNotFoundError(
        f"no local Ollama tag for {base} @ {precision} (tried {candidates}); "
        f"pull one, e.g. `ollama pull {candidates[-1]}`")


def generate_ollama(handle, prompt, max_new_tokens=16, temperature=0.0):
    import requests
    t0 = time.time()
    r = requests.post("http://localhost:11434/api/generate", json={
        "model": handle["tag"], "prompt": prompt, "stream": False,
        "options": {"temperature": temperature, "num_predict": max_new_tokens}})
    r.raise_for_status()
    d = r.json()
    latency = time.time() - t0
    return d.get("response", "").strip(), {
        "prompt_tokens": d.get("prompt_eval_count", 0), "eval_tokens": d.get("eval_count", 0),
        "latency_s": round(latency, 3), "vram_mb": None}  # vram via `ollama ps` / nvidia-smi


BACKENDS = {
    "bitsandbytes": (load_bitsandbytes, generate_bitsandbytes),
    "ollama": (load_ollama, generate_ollama),
}
