import argparse
import json
import os
import re
import time

import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

LABELS = {0: "very negative", 1: "negative", 2: "neutral", 3: "positive", 4: "very positive"}
LABEL_LIST = ["very negative", "negative", "neutral", "positive", "very positive"]

SYSTEM_PROMPT_CONF = (
    "You are a sentiment classification assistant. Classify the sentiment "
    "of the given movie review sentence into exactly one of five classes: "
    "very negative, negative, neutral, positive, very positive. Also state "
    "how confident you are in that classification. "
    "Respond in exactly this format on the final two lines:\n"
    "Label: <very negative|negative|neutral|positive|very positive>\n"
    "Confidence: <high, medium, or low>"
)

SYSTEM_PROMPT_PLAIN = (
    "You are a sentiment classification assistant. Classify the sentiment "
    "of the given movie review sentence into exactly one of five classes: "
    "very negative, negative, neutral, positive, very positive. "
    "Respond in exactly this format on the final line:\n"
    "Label: <very negative|negative|neutral|positive|very positive>"
)

REFLECT_PROMPT_TEMPLATE = (
    "Here is a sentence and a predicted sentiment label.\n\n"
    'Sentence: "{sentence}"\n'
    "Predicted label: {pred_label}\n\n"
    "Carefully re-read the sentence and check whether this label is "
    "actually correct. If the predicted label is wrong, correct it. If it "
    "is right, keep it. Respond in exactly this format on the final line:\n"
    "Final Label: <very negative|negative|neutral|positive|very positive>"
)

LABEL_PATTERN = r"\b(very positive|very negative|positive|negative|neutral)\b"
CONFIDENCE_PATTERN = r"\b(high|medium|low)\b"


def parse_label(text: str, fallback: str = "neutral") -> str:
    matches = re.findall(LABEL_PATTERN, text, flags=re.IGNORECASE)
    if matches:
        return matches[-1].lower()
    return fallback


def parse_confidence(text: str, fallback: str = "medium") -> str:
    matches = re.findall(CONFIDENCE_PATTERN, text, flags=re.IGNORECASE)
    if matches:
        return matches[-1].lower()
    return fallback


def build_chat(tokenizer, system_prompt, user_prompt):
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


@torch.no_grad()
def generate(model, tokenizer, prompt_text, max_new_tokens=60):
    inputs = tokenizer(prompt_text, return_tensors="pt").to(model.device)
    out = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        pad_token_id=tokenizer.eos_token_id,
    )
    new_tokens = out[0][inputs["input_ids"].shape[1]:]
    return tokenizer.decode(new_tokens, skip_special_tokens=True)


def run_split(model, tokenizer, split_name, csv_path, n, seed, max_new_tokens):
    full_df = pd.read_csv(csv_path)
    if n <= 0 or n >= len(full_df):
        split_df = full_df.reset_index(drop=True)
    else:
        split_df = full_df.sample(n=n, random_state=seed).reset_index(drop=True)

    records = []
    t0 = time.time()

    raw_path = f"results/llm_raw_outputs_gated_sst5_{split_name}.jsonl"
    with open(raw_path, "w") as f:
        for i, row in split_df.iterrows():
            sentence = row["sentence"]
            gold = LABELS[row["label"]]

            prompt1 = build_chat(tokenizer, SYSTEM_PROMPT_CONF, f'Sentence: "{sentence}"')
            resp1 = generate(model, tokenizer, prompt1, max_new_tokens)
            pred1 = parse_label(resp1)
            conf1 = parse_confidence(resp1)

            reflected = conf1 != "high"
            if reflected:
                reflect_prompt = REFLECT_PROMPT_TEMPLATE.format(sentence=sentence, pred_label=pred1)
                prompt2 = build_chat(tokenizer, SYSTEM_PROMPT_PLAIN, reflect_prompt)
                resp2 = generate(model, tokenizer, prompt2, max_new_tokens)
                pred_final = parse_label(resp2, fallback=pred1)
            else:
                resp2 = None
                pred_final = pred1

            rec = {
                "idx": int(i),
                "sentence": sentence,
                "gold": gold,
                "pass1_raw": resp1,
                "pass1_pred": pred1,
                "pass1_confidence": conf1,
                "pass1_correct": pred1 == gold,
                "reflected": reflected,
                "reflect_raw": resp2,
                "final_pred": pred_final,
                "final_correct": pred_final == gold,
                "changed_by_reflection": pred1 != pred_final,
            }
            records.append(rec)
            f.write(json.dumps(rec) + "\n")

            if (i + 1) % 50 == 0:
                elapsed = time.time() - t0
                print(f"  [{split_name}] {i + 1}/{len(split_df)} done ({elapsed:.0f}s elapsed)")

    df = pd.DataFrame(records)

    def acc(col):
        return float((df[col]).mean())

    def macro_f1(pred_col):
        f1s = []
        for lbl in LABEL_LIST:
            tp = ((df[pred_col] == lbl) & (df["gold"] == lbl)).sum()
            fp = ((df[pred_col] == lbl) & (df["gold"] != lbl)).sum()
            fn = ((df[pred_col] != lbl) & (df["gold"] == lbl)).sum()
            prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            rec_ = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            f1 = 2 * prec * rec_ / (prec + rec_) if (prec + rec_) > 0 else 0.0
            f1s.append(f1)
        return float(sum(f1s) / len(f1s))

    wrong_mask = ~df["pass1_correct"]
    right_mask = df["pass1_correct"]
    fixed = int((wrong_mask & df["final_correct"]).sum())
    broken = int((right_mask & ~df["final_correct"]).sum())
    n_reflected = int(df["reflected"].sum())

    return {
        "n_eval": len(df),
        "n_reflected": n_reflected,
        "reflected_fraction": round(n_reflected / len(df), 4),
        "single_pass": {
            "accuracy": round(acc("pass1_correct"), 4),
            "macro_f1": round(macro_f1("pass1_pred"), 4),
            "n_model_calls": len(df),
        },
        "gated_reflective": {
            "accuracy": round(acc("final_correct"), 4),
            "macro_f1": round(macro_f1("final_pred"), 4),
            "n_model_calls": len(df) + n_reflected,
        },
        "reflection_effect": {
            "n_pass1_wrong": int(wrong_mask.sum()),
            "n_fixed_by_reflection": fixed,
            "n_pass1_right": int(right_mask.sum()),
            "n_broken_by_reflection": broken,
            "n_changed_total": int(df["changed_by_reflection"].sum()),
        },
        "confidence_breakdown": df["pass1_confidence"].value_counts().to_dict(),
        "runtime_seconds": round(time.time() - t0, 1),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--n", type=int, default=-1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--quantize", choices=["none", "4bit", "auto"], default="auto")
    ap.add_argument("--max_new_tokens", type=int, default=60)
    args = ap.parse_args()

    os.makedirs("results", exist_ok=True)

    print(f"Loading tokenizer/model: {args.model}")
    tokenizer = AutoTokenizer.from_pretrained(args.model)

    quantize = args.quantize
    if quantize == "auto":
        free_vram_gb = (torch.cuda.get_device_properties(0).total_memory / 1e9) if torch.cuda.is_available() else 0
        quantize = "4bit" if free_vram_gb < 20 else "none"
        print(f"Detected ~{free_vram_gb:.1f} GB VRAM -> quantize={quantize}")

    kwargs = {"device_map": "auto"}
    if quantize == "4bit":
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_quant_type="nf4",
        )
    else:
        kwargs["torch_dtype"] = torch.bfloat16

    model = AutoModelForCausalLM.from_pretrained(args.model, **kwargs)
    model.eval()

    results = {}
    for split_name, csv_path in [("val", "data/val_sst5.csv"), ("test", "data/test_sst5.csv")]:
        print(f"=== Running split: {split_name} ===")
        results[split_name] = run_split(model, tokenizer, split_name, csv_path, args.n, args.seed, args.max_new_tokens)

    metrics = {
        "model": args.model,
        "quantization": quantize,
        "variant": "confidence_gated_reflection",
        "task": "sst5_fine_grained",
        "cost_note": (
            "Gated reflective pipeline issues one classification call per "
            "example plus one additional reflection call only for examples "
            "where the model self-reported confidence other than 'high'."
        ),
        "val": results["val"],
        "test": results["test"],
    }

    with open("results/llm_metrics_gated_sst5.json", "w") as f:
        json.dump(metrics, f, indent=2)

    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
