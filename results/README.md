# Results

This folder is where every script in `src/` writes its output. The files
themselves are **not** checked into the repo (see `.gitignore`) — they're
generated artifacts, can be large (`llm_raw_outputs*.jsonl` logs every
prompt/response pair), and are fully reproducible by re-running the
pipeline with `--seed 42` and greedy decoding.

## What gets written here

| File | Produced by | Contents |
|---|---|---|
| `baseline_ml_metrics.json` | `src/run_baseline_ml.py` | TF-IDF+LR accuracy/macro-F1, binary task |
| `baseline_ml_metrics_sst5.json` | `src/run_baseline_ml_sst5.py` | same, SST-5 task |
| `llm_metrics.json` | `src/run_llm_pipeline.py` | single-pass vs. unconditional-reflection accuracy/macro-F1, binary |
| `llm_metrics_sst5.json` | `src/run_llm_pipeline_sst5.py` | same, SST-5 |
| `llm_metrics_gated.json` | `src/run_llm_pipeline_gated.py` | single-pass vs. confidence-gated-reflection accuracy/macro-F1, binary |
| `llm_metrics_gated_sst5.json` | `src/run_llm_pipeline_gated_sst5.py` | same, SST-5 |
| `llm_raw_outputs_{val,test}.jsonl` | `src/run_llm_pipeline.py` | every example: sentence, gold, pass-1 raw output + label, reflection raw output + final label |
| `llm_raw_outputs_sst5_{val,test}.jsonl` | `src/run_llm_pipeline_sst5.py` | same, SST-5 |
| `llm_raw_outputs_gated_{val,test}.jsonl` | `src/run_llm_pipeline_gated.py` | same, plus `pass1_confidence` and `reflected` (whether gating triggered a second pass) |
| `llm_raw_outputs_gated_sst5_{val,test}.jsonl` | `src/run_llm_pipeline_gated_sst5.py` | same, SST-5 |

Feed any `llm_raw_outputs*.jsonl` file (or pair of val+test files) to
`src/analyze_results.py` to get the fixed/broken breakdown and McNemar's
exact test p-value for that run — see the main README's "Reproduce the
statistical test" section.

## Numbers reported in the paper

These are what a full run (`--n -1`, i.e. the complete val/test splits,
`--seed 42`, greedy decoding, `Qwen/Qwen2.5-7B-Instruct`) produced and
what's quoted in `paper/paper.tex`. Re-running the pipeline should land
very close to these — decoding is deterministic (`do_sample=False`) given
the same model weights and precision, but minor drift is possible across
different GPU/driver/library versions or quantization settings.

**Dataset sizes** (after Socher et al. binarization / 5-way binning —
see `src/prepare_data.py` / `src/prepare_data_sst5.py`): binary 825
val / 1,749 test sentences; SST-5 1,044 val / 2,125 test sentences.

### Accuracy (%)

| Method | Binary Val | Binary Test | SST-5 Val | SST-5 Test |
|---|---|---|---|---|
| TF-IDF + Logistic Regression (baseline) | 79.27 | 79.99 | 39.46 | 40.71 |
| Single-pass LLM | 94.18 | 95.83 | 52.30 | 53.88 |
| Unconditional reflection (always reflects) | 94.06 | 95.60 | 53.07 | 53.69 |
| Confidence-gated reflection | 94.42 | 95.88 | 51.44 | 51.62 |

### McNemar's exact test (reflection vs. single-pass, paired on the same examples)

| Variant | Binary Val | Binary Test | SST-5 Val | SST-5 Test |
|---|---|---|---|---|
| Unconditional | p = 1.000 | p = 0.481 | p = 0.366 | p = 0.749 |
| Confidence-gated | p = 1.000 | p = 1.000 | **p = 0.004** | p = 0.871 |

Only one cell (SST-5 validation, confidence-gated) reaches significance
at p < 0.05, and it does not replicate on the larger SST-5 test split —
the paper's conclusion is that reflection's effect on accuracy is
statistically indistinguishable from chance across the board.

### Model calls (cost), summed over val + test

| Variant | Binary | SST-5 |
|---|---|---|
| Single-pass | 2,574 | 3,169 |
| Unconditional reflection | 5,148 (2x) | 6,338 (2x) |
| Confidence-gated reflection | 3,124 | 3,892 |

Confidence-gating triggered a second pass on ~20-23% of examples: binary
val 20.4% (168/825), binary test 21.8% (382/1,749), SST-5 val 23.2%
(242/1,044), SST-5 test 22.6% (481/2,125).
