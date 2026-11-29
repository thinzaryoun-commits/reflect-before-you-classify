# Reflect-Before-You-Classify

Does making an LLM re-examine its own sentiment prediction actually improve
accuracy, or does it just move errors around? This repo holds the full
pipeline for a term project (CPE 663: Cognitive Computing, KMUTT) that
answers that question empirically on the Stanford Sentiment Treebank,
comparing a non-LLM baseline, a single-pass LLM classifier, an
"unconditional" reflective pipeline (always re-checks its own answer),
and a confidence-gated reflective pipeline (only re-checks when it
self-reports low/medium confidence) — on both binary (SST-2) and
fine-grained 5-class (SST-5) sentiment classification.

**Headline finding:** reflection fixes about as many answers as it
breaks. Across every split and every gating strategy, McNemar's exact
test finds the accuracy change from reflection statistically
indistinguishable from chance — the model's self-reported confidence
does not reliably flag which predictions are actually wrong. See
`results/README.md` for the full numbers and `paper/paper.tex` /
`paper/paper.pdf` for the write-up.

## Repository layout

```
.
├── README.md                  <- you are here
├── requirements.txt
├── src/                       <- every script, run from the repo root
│   ├── prepare_data.py            binary SST-2 data prep (Kaggle -> data/*.csv)
│   ├── prepare_data_sst5.py       SST-5 (5-class) data prep
│   ├── run_baseline_ml.py         TF-IDF + Logistic Regression, binary
│   ├── run_baseline_ml_sst5.py    TF-IDF + Logistic Regression, SST-5
│   ├── run_llm_pipeline.py        single-pass vs. unconditional reflection, binary
│   ├── run_llm_pipeline_sst5.py   single-pass vs. unconditional reflection, SST-5
│   ├── run_llm_pipeline_gated.py       single-pass vs. confidence-gated reflection, binary
│   ├── run_llm_pipeline_gated_sst5.py  single-pass vs. confidence-gated reflection, SST-5
│   └── analyze_results.py         McNemar's exact test + fixed/broken breakdown from raw outputs
├── slurm/                     <- cluster job scripts (SLURM)
│   ├── 00_check_gpu.sh
│   ├── submit_job.sbatch              binary: data prep + baseline + unconditional reflection
│   ├── submit_job_gated.sbatch        binary: confidence-gated reflection (run after submit_job.sbatch)
│   ├── submit_job_sst5.sbatch         SST-5: data prep + baseline + unconditional reflection
│   └── submit_job_gated_sst5.sbatch   SST-5: confidence-gated reflection (run after submit_job_sst5.sbatch)
├── demo/
│   └── reflect_before_you_classify_demo.ipynb   <- live Gradio demo (Colab)
├── results/                   <- scripts write here; see results/README.md for the final numbers
├── paper/
│   ├── paper.tex / IEEEtran.cls / paper.pdf     <- the conference-style write-up
└── data/                      <- created by the data-prep scripts (gitignored, not checked in)
```

## How the pipeline works

1. **Data**: `src/prepare_data.py` / `src/prepare_data_sst5.py` download
   the raw Stanford Sentiment Treebank via a Kaggle mirror
   (`atulanandjha/stanford-sentiment-treebank-v2-sst2`) using `kagglehub`,
   then reconstruct the task from the raw continuous sentiment scores
   rather than using a pre-binarized variant:
   - every full sentence's phrase is looked up in `dictionary.txt` to
     get a `phrase_id`, then in `sentiment_labels.txt` to get its
     continuous score in `[0, 1]`;
   - **binary (SST-2)**: score ≤ 0.4 → negative, score ≥ 0.6 →
     positive, anything in between is dropped as neutral (the standard
     Socher et al. recipe);
   - **SST-5**: the same scores are binned into 5 classes across the
     full `[0, 1]` range (very negative … very positive), so no sentence
     is dropped.
   - the treebank's own train/dev/test split assignment (`datasetSplit.txt`)
     is preserved; "val" throughout this repo = the treebank's dev split.

2. **Baseline**: `src/run_baseline_ml.py` / `_sst5.py` fit TF-IDF
   (uni+bigram, 20k features) + Logistic Regression on the training
   split — the non-LLM reference point.

3. **LLM pipelines** (`Qwen/Qwen2.5-7B-Instruct` by default, greedy
   decoding, fixed seed, no sampling):
   - **single-pass**: one classification call per example.
   - **unconditional reflection** (`run_llm_pipeline*.py`): a second
     call always re-examines the first prediction and may revise it.
   - **confidence-gated reflection** (`run_llm_pipeline_gated*.py`):
     the first call also self-reports confidence (high/medium/low); a
     second "reflect" call only fires when confidence is *not* high.
   - every run writes one JSON record per example to
     `results/llm_raw_outputs*.jsonl` (sentence, gold label, pass-1
     raw output + prediction, reflection raw output + final
     prediction) and a rolled-up `results/llm_metrics*.json`.

4. **Statistics**: `src/analyze_results.py` reads any
   `llm_raw_outputs*.jsonl` file(s) and computes the fixed/broken
   breakdown and McNemar's exact test p-value — this is what
   `paper/paper.tex`'s significance claims come from, and it's fully
   reproducible from the raw per-example files with no manual steps.

## Reproduce it

### 1. Environment

```bash
git clone <this-repo-url>
cd reflect-before-you-classify
python -m venv reflect-env
source reflect-env/bin/activate        # on the cluster, same command (no module/conda needed for venv)
pip install -r requirements.txt
```

If your cluster uses `conda` instead, `conda create -n reflect-env
python=3.11 -y && conda activate reflect-env` works the same way — just
adjust the `source .../activate` line in the `.sbatch` files to match.

### 2. Kaggle API token (needed for data prep)

Data prep downloads the dataset from Kaggle via `kagglehub`, which needs
a Kaggle account + API token:

1. Go to kaggle.com/settings/api → "Generate New Token" under "API
   Tokens (Recommended)". The raw token value is shown once — copy it
   immediately.
2. Make it available wherever the scripts run (pick one):
   ```bash
   export KAGGLE_API_TOKEN="paste_your_token_value_here"
   ```
   or
   ```bash
   mkdir -p ~/.kaggle
   echo "paste_your_token_value_here" > ~/.kaggle/access_token
   chmod 600 ~/.kaggle/access_token
   ```
   The legacy `kaggle.json` (from "Legacy API Credentials" on the same
   settings page) also still works if saved to `~/.kaggle/kaggle.json`.

On a SLURM cluster, make sure whichever of these you use is actually
present on the **compute node**, not just the login node — some
clusters don't share `$HOME` between the two.

### 3. Run everything

**Locally / on a single GPU machine, in order:**

```bash
python src/prepare_data.py
python src/run_baseline_ml.py
python src/run_llm_pipeline.py --n -1 --seed 42 --quantize auto
python src/run_llm_pipeline_gated.py --n -1 --seed 42 --quantize auto

python src/prepare_data_sst5.py
python src/run_baseline_ml_sst5.py
python src/run_llm_pipeline_sst5.py --n -1 --seed 42 --quantize auto
python src/run_llm_pipeline_gated_sst5.py --n -1 --seed 42 --quantize auto
```

`--n -1` runs the full val+test splits (what the paper reports); pass a
positive integer (e.g. `--n 200`) to sample a subset for a quick smoke
test. `--quantize auto` picks 4-bit if your GPU has under ~20GB VRAM,
else full bf16 — override with `--quantize 4bit` / `--quantize none`, or
point `--model` at a smaller checkpoint (e.g.
`Qwen/Qwen2.5-1.5B-Instruct`) if the 7B model doesn't fit.

**On a SLURM cluster:**

```bash
bash slurm/00_check_gpu.sh                 # find your GPU partition name
# edit the #SBATCH --partition= line in each .sbatch file to match
sbatch slurm/submit_job.sbatch             # binary: data prep + baseline + unconditional reflection
sbatch slurm/submit_job_gated.sbatch       # binary: confidence-gated reflection (needs data/val.csv from the job above)
sbatch slurm/submit_job_sst5.sbatch        # SST-5: data prep + baseline + unconditional reflection
sbatch slurm/submit_job_gated_sst5.sbatch  # SST-5: confidence-gated reflection (needs data/val_sst5.csv)
squeue -u $USER
tail -f logs/slurm_<jobid>.out
```

Each `.sbatch` script also runs `src/analyze_results.py` on its own
output at the end, so the McNemar p-values print straight into the
SLURM log.

### 4. Reproduce the statistical test on its own

Given any raw-output file(s) already in `results/`:

```bash
python src/analyze_results.py results/llm_raw_outputs_val.jsonl results/llm_raw_outputs_test.jsonl
python src/analyze_results.py results/llm_raw_outputs_gated_sst5_test.jsonl
```

### 5. Live demo

`demo/reflect_before_you_classify_demo.ipynb` is a self-contained Colab
notebook: it installs its own dependencies (`transformers`,
`accelerate`, `bitsandbytes`, `gradio`), loads the model, and launches a
Gradio interface where you type a sentence and see the pass-1
label+confidence, the raw pass-1 output, the final label after
reflection, and whether reflection actually fired. Run it a few minutes
before presenting (model loading takes a couple of minutes) rather than
cold-starting it live — Colab menu: **Runtime > Change runtime type >
GPU (T4 is fine)**.

## Known data-prep discrepancy

The project proposal cites ~6,920 training sentences for binary SST-2
(the commonly-quoted Socher et al. count). Reconstructing the binary
task directly from the raw continuous scores (rather than using a
pre-binarized mirror) yields 6,568 training sentences, 825 validation,
1,749 test — see `results/data_prep_log.txt` if present, or just rerun
`src/prepare_data.py` and check its printed counts. The gap is most
likely phrase-text matching edge cases between `datasetSentences.txt`
and `dictionary.txt` in the raw treebank files (whitespace/escaping
differences cause a handful of sentences to fail the dictionary lookup
and get silently dropped). This doesn't affect the train/val/test split
assignment or label correctness for the sentences that do match.

## Troubleshooting

- **Kaggle download fails (401/403)**: the token isn't set where the
  job actually runs — check `echo $KAGGLE_API_TOKEN` or `cat
  ~/.kaggle/access_token` on the **compute node**, not just the login
  node.
- **Model download fails / times out**: the compute node needs internet
  access to `huggingface.co`. If only the login node has it, pre-cache
  the model there first: `huggingface-cli download
  Qwen/Qwen2.5-7B-Instruct`.
- **CUDA out of memory**: rerun with `--quantize 4bit` explicitly, or a
  smaller model: `--model Qwen/Qwen2.5-1.5B-Instruct`.
- **SLURM job runs out of time**: raise `#SBATCH --time=02:00:00` in the
  relevant `.sbatch` file, or pass `--n 200` (or similar) to sample a
  subset instead of the full split.

## Dataset & model credit

- Stanford Sentiment Treebank: Socher et al., 2013 (*Recursive Deep
  Models for Semantic Compositionality Over a Sentiment Treebank*),
  via the Kaggle mirror `atulanandjha/stanford-sentiment-treebank-v2-sst2`.
- Model: `Qwen/Qwen2.5-7B-Instruct` (Qwen Team, Alibaba), used under its
  open-weights license — no gated access approval required.
