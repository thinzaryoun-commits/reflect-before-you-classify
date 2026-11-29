import glob
import os

import kagglehub
import pandas as pd

KAGGLE_DATASET = "atulanandjha/stanford-sentiment-treebank-v2-sst2"

LABEL_NAMES = {
    0: "very negative",
    1: "negative",
    2: "neutral",
    3: "positive",
    4: "very positive",
}


def find_one(root, patterns):
    for pat in patterns:
        matches = glob.glob(os.path.join(root, "**", pat), recursive=True)
        if matches:
            return matches[0]
    raise FileNotFoundError(f"None of {patterns} found under {root}")


def load_dictionary(path):
    phrase_to_id = {}
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line:
                continue
            phrase, pid = line.rsplit("|", 1)
            phrase_to_id[phrase] = int(pid)
    return phrase_to_id


def load_sentiment_labels(path):
    id_to_score = {}
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        next(f)
        for line in f:
            line = line.strip()
            if not line:
                continue
            pid, score = line.split("|")
            id_to_score[int(pid)] = float(score)
    return id_to_score


def load_dataset_sentences(path):
    df = pd.read_csv(path, sep="\t", encoding="utf-8", encoding_errors="ignore")
    df.columns = [c.strip().lower() for c in df.columns]
    return df


def load_dataset_split(path):
    df = pd.read_csv(path, sep=",", encoding="utf-8", encoding_errors="ignore")
    df.columns = [c.strip().lower() for c in df.columns]
    return df


def score_to_fine(score):
    if score <= 0.2:
        return 0
    if score <= 0.4:
        return 1
    if score <= 0.6:
        return 2
    if score <= 0.8:
        return 3
    return 4


def main():
    os.makedirs("data", exist_ok=True)

    root = kagglehub.dataset_download(KAGGLE_DATASET)

    sentences_path = find_one(root, ["datasetSentences.txt", "*datasetSentences*"])
    split_path = find_one(root, ["datasetSplit.txt", "*datasetSplit*"])
    dict_path = find_one(root, ["dictionary.txt", "*dictionary*"])
    labels_path = find_one(root, ["sentiment_labels.txt", "*sentiment_labels*"])

    sentences_df = load_dataset_sentences(sentences_path)
    split_df = load_dataset_split(split_path)
    phrase_to_id = load_dictionary(dict_path)
    id_to_score = load_sentiment_labels(labels_path)

    merged = sentences_df.merge(split_df, on="sentence_index", how="inner")

    rows = []
    for _, row in merged.iterrows():
        sentence = str(row["sentence"])
        pid = phrase_to_id.get(sentence)
        if pid is None:
            continue
        score = id_to_score.get(pid)
        if score is None:
            continue
        label = score_to_fine(score)
        rows.append(
            {
                "sentence": sentence,
                "label": label,
                "splitset_label": int(row["splitset_label"]),
            }
        )

    full_df = pd.DataFrame(rows)

    train_df = full_df[full_df["splitset_label"] == 1][["sentence", "label"]].reset_index(drop=True)
    test_df = full_df[full_df["splitset_label"] == 2][["sentence", "label"]].reset_index(drop=True)
    dev_df = full_df[full_df["splitset_label"] == 3][["sentence", "label"]].reset_index(drop=True)

    train_df.to_csv("data/train_sst5.csv", index=False)
    dev_df.to_csv("data/val_sst5.csv", index=False)
    test_df.to_csv("data/test_sst5.csv", index=False)

    print(f"train: {len(train_df)} rows -> data/train_sst5.csv")
    print(f"dev:   {len(dev_df)} rows -> data/val_sst5.csv")
    print(f"test:  {len(test_df)} rows -> data/test_sst5.csv")
    print("label meaning:", LABEL_NAMES)


if __name__ == "__main__":
    main()
