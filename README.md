# How Small, How Quantized? Tokenizer ≫ Size ≫ Quantization for Amharic SLMs on Consumer GPUs

Code, paper source and results for a study of how tokenizer choice, model size and weight
quantization affect Amharic task accuracy in small language models running on one 4 GB
consumer GPU.

An EthioNeural research project.

- **Author:** Matiwos Desalegn, EthioNeural, Addis Ababa, Ethiopia
  ([ORCID 0009-0000-4912-2728](https://orcid.org/0009-0000-4912-2728))
- **Preprint:** [doi.org/10.5281/zenodo.25717176](https://doi.org/10.5281/zenodo.25717176) (Zenodo)
- **Code archive:** [doi.org/10.5281/zenodo.25719184](https://doi.org/10.5281/zenodo.25719184) (Zenodo, all
  releases; v1.0.0 is [10.5281/zenodo.25719185](https://doi.org/10.5281/zenodo.25719185))
- **Paper (PDF):** [paper/amharic-slm-quantization.pdf](paper/amharic-slm-quantization.pdf)
- **Summary page:** https://ethioneural.com/research/amharic-slm-quantization

## Findings

- **The tokenizer comes first.** Tokenizer fertility for Ge'ez script ranges from 3.93x
  (Gemma 2) to 9.47x (Llama 3.2) the English rate, and it tracks baseline Amharic accuracy on
  MasakhaNEWS (Pearson r = -0.97, p = 0.03, four tokenizer families). English accuracy stays
  comparatively flat.
- **4-bit holds, 3-bit breaks.** For Qwen 2.5 3B on MasakhaNEWS, Amharic accuracy is 44.6% at
  q8_0, 41.3% at q4_K_M and 19.8% at q3_K_M; English is 68.5%, 69.4% and 57.8%. The q8_0 to
  q3_K_M drop is 14.0 points larger for Amharic. At q2_K neither language produces usable labels.
- **A small QLoRA run does not recover the loss.** One QLoRA epoch on the 4-bit Qwen 2.5 0.5B
  moves Amharic AfriSenti accuracy from 37.1% to 33.3%: the tuned model predicts "neutral" for
  every held-out probe.
- **Ordering for the tested setups:** tokenizer, then model size, then quantization down to
  4-bit.

These results cover two scoped classification tasks, six checkpoints from four tokenizer
families and one laptop GPU. Read the Limitations section of the paper before applying them to
other languages, tasks, models or hardware.

## Setup

| Part | What was used |
| --- | --- |
| Models | Qwen 2.5 (0.5B, 3B, 7B), Llama 3.2 3B, Gemma 2 2B, Phi-4 mini (instruction-tuned) |
| Precision, deployment | GGUF through Ollama: q8_0, q4_K_M, q3_K_M, q2_K |
| Precision, controlled | Hugging Face + bitsandbytes on identical weights: fp16, int8, nf4 (Qwen 2.5 0.5B) |
| Tasks | MasakhaNEWS topic classification (Amharic and English); AfriSenti sentiment (Amharic) paired with TweetEval sentiment (English) |
| Protocol | Stratified sampling with seed 321, temperature 0, at most 16 new tokens; unparseable answers count as wrong |
| Hardware | One NVIDIA RTX 3050 laptop GPU, 4 GB |

## Repository layout

```
config.yaml              experiment matrix: models, precisions, tasks, decoding
src/
  tokenizer_fertility.py tokens per word, Amharic and English, per tokenizer (CPU only)
  tasks.py               dataset loaders and prompts
  inference.py           two backends: Ollama (GGUF) and Hugging Face + bitsandbytes
  run_eval.py            resumable evaluation loop, one CSV per cell
  metrics.py             accuracy with bootstrap intervals, degradation, figures
  qlora_finetune.py      QLoRA recovery experiment
paper/                   LaTeX source of the paper (ACL format) and its figures
paper-results/           the outputs behind the paper's tables (see paper-results/README.md)
```

## Reproduce

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env      # add HF_TOKEN for the gated Llama 3.2 and Gemma 2 weights

# 1. Tokenizer fertility on 100 paired MasakhaNEWS headlines (no GPU needed)
python src/tokenizer_fertility.py --config config.yaml --real-data

# 2. GGUF precision sweep (needs `ollama serve` on localhost:11434 and the models pulled)
python src/run_eval.py --config config.yaml --task masakhanews --backend ollama
python src/run_eval.py --config config.yaml --task afrisenti --backend ollama

# 3. Controlled precision check on identical weights
python src/run_eval.py --config config.yaml --task masakhanews --backend bitsandbytes --models qwen2.5-0.5b
python src/run_eval.py --config config.yaml --task afrisenti --backend bitsandbytes --models qwen2.5-0.5b

# 4. Tables and figures
python src/metrics.py --results results --out results/analysis
```

`run_eval.py` appends to one CSV per cell and skips rows already written, so an interrupted
sweep resumes where it stopped. Use `--models` and `--precisions` to run part of the matrix.

To rebuild the tables without running any model, see `paper-results/README.md`.

## Data

The datasets are downloaded from their original sources at run time and are not redistributed
in this repository. Each keeps its own license.

- MasakhaNEWS: Hugging Face `masakhane/masakhanews`, Amharic and English test splits
- AfriSenti (SemEval-2023 Task 12): Amharic tweets from the `afrisenti-semeval/afrisent-semeval-2023` GitHub repository
- TweetEval sentiment: Hugging Face `cardiffnlp/tweet_eval`, the English comparator

## The paper

The compiled paper is `paper/amharic-slm-quantization.pdf` (6 pages). The LaTeX source is in
`paper/`. Build it with `latexmk -pdf main.tex` inside `paper/`, or upload the folder to Overleaf.

## Citation

The paper is an EthioNeural preprint on Zenodo:
[doi.org/10.5281/zenodo.25717176](https://doi.org/10.5281/zenodo.25717176).

```bibtex
@misc{desalegn2026howsmall,
  title     = {How Small, How Quantized? Tokenizer $\gg$ Size $\gg$ Quantization for Amharic {SLMs} on Consumer {GPUs}},
  author    = {Desalegn, Matiwos},
  year      = {2026},
  month     = dec,
  publisher = {Zenodo},
  version   = {v1},
  doi       = {10.5281/zenodo.25717176},
  url       = {https://doi.org/10.5281/zenodo.25717176},
  note      = {Preprint. EthioNeural, Addis Ababa, Ethiopia}
}
```

GitHub's "Cite this repository" button reads the same entry from `CITATION.cff`.

## License

- Code (`src/`, `config.yaml`): MIT, see `LICENSE`.
- Paper text and figures (`paper/`) and the results in `paper-results/`: CC BY 4.0. The gold
  labels in `paper-results/` come from the datasets above and keep their licenses.
- `paper/acl.sty` and `paper/acl_natbib.bst` are the ACL style files and keep their own terms.

Questions and corrections are welcome as GitHub issues.
