"""
qlora_finetune.py  —  the recovery experiment (skeleton).

Question: does cheap QLoRA fine-tuning on public Amharic task data recover the accuracy that
4-bit quantization costs? Train a LoRA adapter on a 4-bit base (fits 8GB), then re-run eval and
compare to the un-tuned 4-bit number from run_eval.py.

Usage:
    python src/qlora_finetune.py --config config.yaml
Then re-evaluate the adapter and feed results back into metrics.py.

NOTE: train on a public Amharic *train* split only; evaluate on the held-out *test* split used
by run_eval.py. Keep splits disjoint (no leakage).
"""
from __future__ import annotations
import argparse
import yaml


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    q = cfg["qlora"]
    model_cfg = next(m for m in cfg["models"] if m["name"] == q["base_model"])

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from trl import SFTTrainer, SFTConfig

    # bf16 throughout (RTX 3050 is Ampere → supports bf16): avoids the fp16 grad-scaler error
    # "_amp_foreach_non_finite_check_and_unscale_cuda not implemented for BFloat16".
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
    tok = AutoTokenizer.from_pretrained(model_cfg["hf"])
    model = AutoModelForCausalLM.from_pretrained(model_cfg["hf"], quantization_config=bnb,
                                                 device_map={"": 0})   # force all on GPU (no CPU offload)
    model = prepare_model_for_kbit_training(model)

    lora = LoraConfig(r=q["r"], lora_alpha=q["alpha"], lora_dropout=q["dropout"],
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
                      task_type="CAUSAL_LM")
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()

    # SFT dataset from the public Amharic TRAIN split, same template as tasks.PROMPTS -> gold label.
    # Trains on `train`, while run_eval.py evaluates on `test` (disjoint splits → no leakage).
    train_ds = build_sft_dataset(cfg, q["task"], tok)
    print(f"SFT train examples: {len(train_ds)}")

    args_tr = SFTConfig(                       # trl>=1: SFTConfig (subclasses TrainingArguments)
        output_dir=f"results/qlora-{q['base_model']}-{q['task']}",
        num_train_epochs=q["epochs"], learning_rate=q["lr"],
        per_device_train_batch_size=2, gradient_accumulation_steps=8,  # eff. batch 16; fits 4GB no-ckpt
        bf16=True, logging_steps=10, save_strategy="no", report_to="none",
        assistant_only_loss=True,      # loss on the LABEL tokens only — not the prompt (key for SLMs)
        max_length=q.get("max_len", 128))

    trainer = SFTTrainer(model=model, args=args_tr, train_dataset=train_ds, processing_class=tok)
    trainer.train()
    trainer.save_model()

    # --- Recovery measurement: eval the tuned 4-bit model on the held-out Amharic TEST split ---
    after = evaluate_amharic(model, tok, cfg, q["task"])
    before = q.get("base_acc_amharic")
    print(f"\n=== QLoRA recovery ({q['base_model']} / {q['task']}, Amharic) ===")
    if before is not None:
        print(f"  un-tuned nf4 : {before*100:5.1f}%")
        print(f"  + QLoRA      : {after*100:5.1f}%   (Δ {(after-before)*100:+.1f} pp)")
    else:
        print(f"  + QLoRA Amharic test acc: {after*100:.1f}%")


def _train_cfg_task(cfg, task):
    """A copy of the task config pointing at the TRAIN split, sampling effectively all of it."""
    ct = dict(cfg["tasks"][task])
    ct["split"] = "train"
    ct["sample_size"] = 1_000_000          # stratified_sample caps at availability → all train rows
    return ct


def build_sft_dataset(cfg, task, tok):
    """Amharic TRAIN split → SFT examples via the same loaders + prompt template run_eval.py uses
    at test time (so train/eval formatting match). Disjoint from the test split → no leakage."""
    import sys, os
    sys.path.insert(0, os.path.dirname(__file__))
    from datasets import Dataset
    from tasks import LOADERS, build_prompt

    samples = LOADERS[task](_train_cfg_task(cfg, task), "amharic", cfg["seed"])
    labels = sorted({s["label"] for s in samples})
    # Conversational format → SFTTrainer applies the chat template and (with assistant_only_loss)
    # computes loss on the LABEL tokens only, not the long prompt.
    messages = [[{"role": "user", "content": build_prompt(task, s["text"], labels)},
                 {"role": "assistant", "content": s["label"]}] for s in samples]
    return Dataset.from_dict({"messages": messages})


def evaluate_amharic(model, tok, cfg, task):
    """Greedy-decode the tuned model on the Amharic TEST split; return accuracy. Mirrors
    run_eval.py's normalize() so numbers are comparable to the un-tuned baseline."""
    import sys, os, torch
    sys.path.insert(0, os.path.dirname(__file__))
    from tasks import LOADERS, build_prompt
    from run_eval import normalize

    samples = LOADERS[task](cfg["tasks"][task], "amharic", cfg["seed"])
    labels = sorted({s["label"] for s in samples})
    model.eval()
    correct = 0
    for s in samples:
        prompt = build_prompt(task, s["text"], labels)
        msgs = [{"role": "user", "content": prompt}]
        inputs = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt",
                                         return_dict=True).to(model.device)
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=cfg["max_new_tokens"], do_sample=False,
                                 pad_token_id=tok.eos_token_id)
        raw = tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        correct += int(normalize(raw, labels) == s["label"])
    return correct / max(len(samples), 1)


if __name__ == "__main__":
    main()
