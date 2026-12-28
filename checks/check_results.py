"""Results of the three hand checks, from the filled sheets.

Run from the repo root: python -m checks.check_results
"""

import json
from collections import Counter

import numpy as np
import pandas as pd

from src.run import load_lexicon
from src.tagging import is_sentiment, tokenize

MODELS = ["qwen1.5b", "qwen3b"]
SEEDS = [0, 1, 2]
N_BOOTSTRAP = 10_000
BOOTSTRAP_SEED = 42


def read_csv(path: str) -> pd.DataFrame:
    """Read a CSV and keep empty cells as empty strings."""
    return pd.read_csv(path, keep_default_na=False)


def split_words(cell: str) -> Counter:
    """Turn 'good; good; plot' into a count per word: {good: 2, plot: 1}."""
    return Counter(word.strip() for word in cell.split(";") if word.strip())


# ---------------------------------------------------------------- check 1: lexicon tagging
def tagging_precision(sheet: pd.DataFrame) -> tuple[int, int]:
    """Return the number of correct tagged words and the number of tagged words."""
    n_tagged, n_wrong = 0, 0
    for row in sheet.itertuples():
        tagged, wrong = split_words(row.tagged_words), split_words(row.wrong_tags)
        if wrong - tagged:
            raise ValueError(f"id {row.id}: wrong_tags has words that are not in tagged_words")
        n_tagged += tagged.total()
        n_wrong += wrong.total()
    return n_tagged - n_wrong, n_tagged


# ---------------------------------------------------------------- check 2: gold labels
def label_counts(sheet: pd.DataFrame, key: pd.DataFrame) -> dict[str, int]:
    """Count the reviews with the right label, natural typos and an unchanged meaning."""
    if list(sheet["id"]) != list(key["id"]):
        raise ValueError("the sheet and the key do not have the same ids in the same order")
    return {
        "label kept": int((sheet["my_label"] == key["gold"]).sum()),
        "typos look natural": int((sheet["typos_natural"] == "yes").sum()),
        "meaning kept": int((sheet["meaning_kept"] == "yes").sum()),
    }


# ---------------------------------------------------------------- check 3: flips
def flip_hits(sheet: pd.DataFrame) -> pd.Series:
    """Return, for each flip, whether we judged that an opinion word was hit."""
    for row in sheet.itertuples():
        changed = {change.split(" -> ")[0].strip() for change in row.changes.split(";")}
        chosen = set(split_words(row.which_word))
        if chosen - changed:
            raise ValueError(f"id {row.id}: which_word has words that were not changed")
        if (row.sentiment_word_hit == "yes") != bool(chosen):
            raise ValueError(f"id {row.id}: which_word does not match sentiment_word_hit")
    return sheet["sentiment_word_hit"] == "yes"


def typo_table(model: str, lexicon: set[str]) -> pd.DataFrame:
    """One row per (seed, review) that the model gets right when clean, with 20 % typos.

    flipped: the model is wrong with the typos. hit: a typo falls on a lexicon word.
    """
    clean = pd.read_csv(f"results/{model}__clean.csv").set_index("id")
    right = clean.index[clean["pred"] == clean["gold"]]
    tables = []
    for seed in SEEDS:
        condition = f"typo_review_r20_s{seed}"
        typo = pd.read_csv(f"results/{model}__{condition}.csv").set_index("id").loc[right]
        texts = read_csv(f"results/corruptions/{condition}.csv").set_index("id").loc[right]
        hit = [
            any(is_sentiment(tokenize(text)[i], lexicon) for i in json.loads(positions))
            for text, positions in zip(texts["original"], texts["changed_indices"], strict=True)
        ]
        flipped = typo["pred"] != typo["gold"]
        tables.append(pd.DataFrame({"id": right, "flipped": flipped.to_numpy(), "hit": hit}))
    return pd.concat(tables, ignore_index=True)


def same_review_effect(table: pd.DataFrame) -> pd.DataFrame:
    """Flip rate of each review in the seeds with a hit and in the seeds without one.

    Only reviews that have both kinds of seeds are kept, so each review is compared with itself.
    """
    rates = table.groupby(["id", "hit"])["flipped"].mean().unstack().dropna()
    return rates.rename(columns={True: "hit", False: "not_hit"})


def bootstrap_ci(differences: np.ndarray) -> tuple[float, float]:
    """95 % percentile interval of the mean, resampling reviews."""
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    n = len(differences)
    means = [differences[rng.integers(0, n, n)].mean() for _ in range(N_BOOTSTRAP)]
    low, high = np.percentile(means, [2.5, 97.5])
    return float(low), float(high)


def main() -> None:
    """Print the results of the three checks, before and after the revision."""
    label_key, flip_key = read_csv("checks/2_labels_key.csv"), read_csv("checks/3_flips_key.csv")
    for name, suffix in [("first answers", "_first"), ("after revision", "")]:
        print(f"--- {name}")
        correct, total = tagging_precision(read_csv(f"checks/1_tagging{suffix}.csv"))
        print(f"1. lexicon precision: {correct} / {total} = {correct / total:.1%}")
        labels = read_csv(f"checks/2_labels{suffix}.csv")
        for question, count in label_counts(labels, label_key).items():
            print(f"2. {question}: {count} / {len(labels)}")
        if suffix:
            continue  # the first flip answers have one word that was not changed (see ai_log.md)
        flips = read_csv("checks/3_flips.csv")
        hits, lexicon_hits = flip_hits(flips), flip_key["n_hit"] > 0
        print(f"3. flips with an opinion word hit: {hits.sum()} / {len(flips)}")
        print(f"3. same flips, according to the lexicon: {lexicon_hits.sum()} / {len(flips)}")
        print(f"3. hits seen by us but not by the lexicon: {(hits & ~lexicon_hits).sum()}")

    print("--- all reviews, 20 % typos (lexicon words)")
    lexicon = load_lexicon()
    for model in MODELS:
        table = typo_table(model, lexicon)
        share = table.groupby("flipped")["hit"].mean()
        print(f"{model}: hit in {share[True]:.1%} of flips, {share[False]:.1%} of non-flips")
        rates = same_review_effect(table)
        difference = (rates["hit"] - rates["not_hit"]).to_numpy()
        low, high = bootstrap_ci(difference)
        print(
            f"{model}: same review ({len(rates)}), flip rate {rates['hit'].mean():.1%} with a hit, "
            f"{rates['not_hit'].mean():.1%} without, difference "
            f"{100 * difference.mean():.1f} points [{100 * low:.1f}, {100 * high:.1f}]"
        )


if __name__ == "__main__":
    main()
