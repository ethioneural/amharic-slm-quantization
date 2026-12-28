# Paper results

The outputs behind the paper's tables and figures, from the June 2026 runs.

## per-item/

One CSV per cell, named `model__precision__task__language__runN.csv`.

| Column | Meaning |
| --- | --- |
| `idx` | position of the example in the seeded test sample (seed 321, see `src/tasks.py`) |
| `gold` | the dataset's label |
| `pred_raw` | the model's raw answer (at most 16 new tokens) |
| `pred` | the label parsed from the answer |
| `correct` | 1 if `pred` equals `gold`, else 0 |
| `prompt_tokens`, `eval_tokens` | tokens in the prompt and in the answer |
| `latency_s` | seconds per example |
| `vram_mb` | GPU memory in MB (bitsandbytes runs only) |

The input text column is removed, because the datasets are not redistributed here. In 28 of the
24,834 rows the raw answer repeated 12 or more characters of the input; there `pred_raw` reads
`[removed: repeats input text]`. The `pred` and `correct` columns are unchanged.

## analysis/

Written by `src/metrics.py` from the per-item files:

- `accuracy_by_cell.csv`: accuracy per cell with bootstrap confidence intervals;
- `amharic_vs_english_gap.csv`: Amharic minus English accuracy per model, task and precision;
- `degradation.csv`: the drop from each model's highest precision that was run;
- the degradation-curve and fertility-versus-accuracy figures.

One cell, Phi-4 mini at q4_K_M on English sentiment (TweetEval, 67.7% in the paper), has its
summary row in `accuracy_by_cell.csv` but no per-item file.

## tokenizer_fertility.csv and .png

Tokens per word for Amharic and English per tokenizer, on 100 paired MasakhaNEWS headlines.

## Rebuild the tables without running a model

```bash
mkdir -p results
cp paper-results/per-item/*.csv results/
python src/metrics.py --results results --out results/analysis --fertility paper-results/tokenizer_fertility.csv
```

`metrics.py` reads only the `correct` and `latency_s` columns, so the removed text does not
affect the numbers.
