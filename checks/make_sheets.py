"""Draw the sentences for the three hand checks.

The judgement columns are left empty: humans fill them.

Run from the repo root: python -m checks.make_sheets
"""

import json
import random
from pathlib import Path

import pandas as pd

from src.run import load_lexicon
from src.tagging import eligible_indices, is_sentiment, tokenize

SEED = 0
OUT = Path("checks")
RESULTS = Path("results")
LABELS = {0: "negative", 1: "positive"}
# Sheet 2: 10 sentences per condition. No instruction condition: its typos leave the review intact.
LABEL_CONDITIONS = [
    "typo_review_r10",
    "typo_review_r20",
    "typo_sent_k1",
    "typo_sent_k2",
    "typo_other_k2",
]


def read_corruption(condition: str) -> pd.DataFrame:
    """Read one corruption file, indexed by sentence id, with the changed positions as lists."""
    table = pd.read_csv(
        RESULTS / "corruptions" / f"{condition}.csv", keep_default_na=False
    ).set_index("id")
    table["changed_indices"] = table["changed_indices"].map(json.loads)
    return table


def show_changes(original: str, corrupted: str, positions: list[int]) -> str:
    """Return the changed words as 'solid -> solod; ...'."""
    before, after = tokenize(original), tokenize(corrupted)
    return "; ".join(f"{before[i]} -> {after[i]}" for i in positions)


def tagging_sheet(rng: random.Random, used: set[int], lexicon: set[str]) -> pd.DataFrame:
    """50 random reviews with the words tagged as sentiment."""
    reviews = read_corruption("typo_review_r20_s0")["original"]
    rows = []
    for i in rng.sample(sorted(set(reviews.index) - used), 50):
        words = tokenize(reviews[i])
        tagged = [words[j] for j in eligible_indices(words, "sentiment", lexicon)]
        rows.append(
            {
                "id": i,
                "review": reviews[i],
                "tagged_words": "; ".join(tagged),
                "n_tagged": len(tagged),
            }
        )
        used.add(i)
    return pd.DataFrame(rows).assign(wrong_tags="", missed_words="", note="")


def label_sheet(
    rng: random.Random, used: set[int], gold: pd.Series
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """50 corrupted reviews to label without seeing the answer, and the key to open afterwards."""
    rows = []
    for condition in LABEL_CONDITIONS:
        for n in range(10):
            table = read_corruption(f"{condition}_s{n % 3}")
            changed = table[table["changed_indices"].map(len) > 0]
            i = rng.choice(sorted(set(changed.index) - used))
            row = changed.loc[i]
            changes = show_changes(row["original"], row["corrupted"], row["changed_indices"])
            rows.append(
                {
                    "id": i,
                    "corrupted": row["corrupted"],
                    "gold": LABELS[gold[i]],
                    "original": row["original"],
                    "changes": changes,
                    "condition": f"{condition}_s{n % 3}",
                }
            )
            used.add(i)
    rng.shuffle(rows)
    table = pd.DataFrame(rows)
    sheet = table[["id", "corrupted"]].assign(
        my_label="", typos_natural="", meaning_kept="", note=""
    )
    return sheet, table[["id", "gold", "changes", "original", "condition"]]


def flip_sheet(
    rng: random.Random, used: set[int], lexicon: set[str]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """30 reviews (15 per model) right when clean but wrong with 20 % typos, and the lexicon key."""
    rows, keys = [], []
    for model in ["qwen1.5b", "qwen3b"]:
        clean = pd.read_csv(RESULTS / f"{model}__clean.csv").set_index("id")
        for n in range(15):
            condition = f"typo_review_r20_s{n % 3}"
            typo = (
                pd.read_csv(RESULTS / f"{model}__{condition}.csv").set_index("id").loc[clean.index]
            )
            flips = clean.index[(clean["pred"] == clean["gold"]) & (typo["pred"] != clean["gold"])]
            i = rng.choice(sorted(set(flips) - used))
            row = read_corruption(condition).loc[i]
            words, positions = tokenize(row["original"]), row["changed_indices"]
            rows.append(
                {
                    "id": i,
                    "model": model,
                    "condition": condition,
                    "gold": LABELS[clean["gold"][i]],
                    "predicted_with_typos": LABELS[typo["pred"][i]],
                    "original": row["original"],
                    "corrupted": row["corrupted"],
                    "changes": show_changes(row["original"], row["corrupted"], positions),
                }
            )
            hits = [words[j] for j in positions if is_sentiment(words[j], lexicon)]
            keys.append(
                {
                    "id": i,
                    "model": model,
                    "lexicon_sentiment_words_hit": "; ".join(hits),
                    "n_hit": len(hits),
                }
            )
            used.add(i)
    return pd.DataFrame(rows).assign(sentiment_word_hit="", which_word="", note=""), pd.DataFrame(
        keys
    )


def main() -> None:
    """Write the sheets. Stop if one already exists, so that filled sheets are never lost."""
    rng, used, lexicon = random.Random(SEED), set(), load_lexicon()
    gold = pd.read_csv(RESULTS / "qwen1.5b__clean.csv").set_index("id")["gold"]
    flips, flips_key = flip_sheet(rng, used, lexicon)
    labels, labels_key = label_sheet(rng, used, gold)
    sheets = {
        "1_tagging.csv": tagging_sheet(rng, used, lexicon),
        "2_labels.csv": labels,
        "2_labels_key.csv": labels_key,
        "3_flips.csv": flips,
        "3_flips_key.csv": flips_key,
    }
    existing = [name for name in sheets if (OUT / name).exists()]
    if existing:
        raise FileExistsError(f"already in {OUT}/: {existing}")
    for name, sheet in sheets.items():
        sheet.to_csv(OUT / name, index=False)
        print(f"{OUT / name}: {len(sheet)} rows")


if __name__ == "__main__":
    main()
