"""Files for report_MAHE_JOHNSON.tex: the numbers of the hand checks and one compact figure.

Run from the repo root, after report.make_numbers:  python -m report.make_arxiv
"""

import json
from pathlib import Path

import pandas as pd
from matplotlib.figure import Figure

from checks.check_results import (
    MODELS,
    bootstrap_ci,
    flip_hits,
    label_counts,
    read_csv,
    same_review_effect,
    split_words,
    tagging_precision,
    typo_table,
)
from src.run import load_lexicon
from src.stats import GRID, SERIES_COLORS, TEXT, TEXT_SECONDARY
from src.tagging import is_sentiment, tokenize

FIGURES = Path("report/figures")
NAMES = {"qwen1.5b": "1.5B", "qwen3b": "3B"}
SIZES = {"qwen1.5b": "small", "qwen3b": "large"}


def points(fraction: float) -> str:
    """Turn a fraction into points with 1 decimal and a LaTeX minus sign."""
    return f"{100 * fraction:.1f}".replace("-", "$-$")


def mean_letters(arm: str) -> float:
    """Mean number of letters of the words hit in one H1 arm (k = 1, all seeds)."""
    lengths = []
    for seed in range(3):
        table = read_csv(f"results/corruptions/typo_{arm}_k1_s{seed}.csv")
        for text, positions in zip(table["original"], table["changed_indices"], strict=True):
            words = tokenize(text)
            lengths += [sum(c.isalpha() for c in words[i]) for i in json.loads(positions)]
    return sum(lengths) / len(lengths)


def check_numbers() -> dict[str, str]:
    """Return every number of the hand checks quoted in the report."""
    numbers = {}
    label_key = read_csv("checks/2_labels_key.csv")
    for name, suffix in [("first", "_first"), ("final", "")]:
        correct, total = tagging_precision(read_csv(f"checks/1_tagging{suffix}.csv"))
        numbers |= {f"tag.{name}": correct, f"tag.{name}.pct": round(100 * correct / total)}
        numbers["tag.total"] = total
        counts = label_counts(read_csv(f"checks/2_labels{suffix}.csv"), label_key)
        for question, count in counts.items():
            numbers[f"label.{question.split()[0]}.{name}"] = count

    lexicon = load_lexicon()
    flips, flip_key = read_csv("checks/3_flips.csv"), read_csv("checks/3_flips_key.csv")
    hits, by_lexicon = flip_hits(flips), flip_key["n_hit"] > 0
    numbers |= {
        "flips.hit": hits.sum(),
        "flips.lexicon": by_lexicon.sum(),
        "flips.missed": (hits & ~by_lexicon).sum(),
        "flips.nohit": (~hits).sum(),
        "flips.total": len(hits),
    }
    for row in flips.itertuples():  # a lexicon hit is recomputed here, not only read from the key
        changed = [change.split(" -> ")[0] for change in row.changes.split("; ")]
        n_hit = sum(is_sentiment(word, lexicon) for word in changed)
        if n_hit != flip_key.set_index("id")["n_hit"][row.id]:
            raise ValueError(f"id {row.id}: lexicon key does not match")
    for model in MODELS:
        size, table = SIZES[model], typo_table(model, lexicon)
        share, rates = table.groupby("flipped")["hit"].mean(), same_review_effect(table)
        difference = (rates["hit"] - rates["not_hit"]).to_numpy()
        low, high = bootstrap_ci(difference)
        numbers |= {
            f"share.{size}.flip": points(share[True]),
            f"share.{size}.nonflip": points(share[False]),
            f"same.{size}.hit": points(rates["hit"].mean()),
            f"same.{size}.nothit": points(rates["not_hit"].mean()),
            f"same.{size}.diff": points(difference.mean()),
            f"same.{size}.ci": f"[{points(low)}, {points(high)}]",
        }
    for name, folder in [("own", "pilot"), ("temporary", "pilot_standin")]:
        pilot = read_csv(f"results/{folder}/corruptions/typo_review_r20_s0.csv")
        n_changed = pilot["changed_indices"].map(lambda positions: len(json.loads(positions)))
        numbers[f"pilot.{name}.words"] = f"{n_changed.mean():.1f}"
    numbers["len.sent"] = f"{mean_letters('sent'):.1f}"
    numbers["len.other"] = f"{mean_letters('other'):.1f}"
    wrong = read_csv("checks/1_tagging.csv")["wrong_tags"].map(split_words)
    numbers["tag.wrong"] = sum(words.total() for words in wrong)
    return {f"chk.{key}": str(value) for key, value in numbers.items()}


def style(ax: object) -> None:
    """Keep only the light grid and the bottom axis."""
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(TEXT_SECONDARY)
    ax.tick_params(colors=TEXT_SECONDARY, labelcolor=TEXT, labelsize=7, length=2)
    ax.set_axisbelow(True)


def plot_results(path: Path) -> None:
    """Accuracy lost against the typo rate for each model, and the H1 differences."""
    h3, h1 = pd.read_csv(FIGURES / "h3.csv"), pd.read_csv(FIGURES / "h1.csv")
    fig = Figure(figsize=(5.5, 1.75), layout="constrained")
    axes = fig.subplots(1, 3, width_ratios=[1, 1, 1.15])
    axes[1].sharey(axes[0])
    for ax, letter, model in zip(axes, "ab", MODELS, strict=False):
        for shift, location in [(-0.25, "review"), (0.25, "instruction")]:
            rows = h3[(h3["model"] == model) & (h3["location"] == location)].sort_values("rate")
            drop = 100 * rows["drop"]
            low = (drop - 100 * rows["drop_lo"]).fillna(0)
            high = (100 * rows["drop_hi"] - drop).fillna(0)
            ax.errorbar(
                100 * rows["rate"] + shift,
                drop,
                yerr=[low, high],
                color=SERIES_COLORS[location],
                marker="o" if location == "review" else "s",
                markersize=3.5,
                linewidth=1.4,
                elinewidth=0.9,
                label=f"typos in the {location}",
            )
        ax.set_title(f"({letter}) Qwen2.5-{NAMES[model]}", fontsize=8, color=TEXT)
        ax.set_xticks([0, 5, 10, 20], ["0", "5", "10", "20"])
        ax.set_xlabel("typo rate (%)", fontsize=7.5, color=TEXT)
        ax.grid(axis="y", color=GRID, linewidth=0.6)
        style(ax)
    axes[0].set_ylabel("accuracy lost (points)", fontsize=7.5, color=TEXT)
    axes[0].legend(frameon=False, fontsize=6.5, loc="upper left", borderaxespad=0.1)

    ax, labels = axes[2], []
    for y, row in enumerate(h1.itertuples()):
        difference, low, high = 100 * row.diff, 100 * row.diff_lo, 100 * row.diff_hi
        ax.plot([low, high], [y, y], color=TEXT_SECONDARY, linewidth=1.2)
        ax.plot(difference, y, "o", color=TEXT, markersize=4)
        ax.annotate(f"{difference:.1f}", (difference, y), xytext=(0, 3.5), ha="center",
                    textcoords="offset points", fontsize=6.5, color=TEXT)  # fmt: skip
        labels.append(f"{NAMES[row.model]}, k={row.k}")
    ax.axvline(0, color=TEXT_SECONDARY, linewidth=0.8, linestyle=(0, (3, 2)))
    ax.set_yticks(range(len(labels)), labels)
    ax.set_ylim(len(labels) - 0.5, -0.7)
    ax.set_xlim(-0.6, 5.6)
    ax.set_title("(c) Sentiment vs other words", fontsize=8, color=TEXT)
    ax.set_xlabel("extra accuracy lost (points)", fontsize=7.5, color=TEXT)
    ax.grid(axis="x", color=GRID, linewidth=0.6)
    style(ax)
    fig.savefig(path)


def main() -> None:
    """Write numbers_checks.tex and arxiv_results.pdf."""
    lines = ["% Generated by report/make_arxiv.py -- do not edit by hand."]
    for key, value in check_numbers().items():
        lines.append(f"\\expandafter\\def\\csname R@{key}\\endcsname{{{value}}}")
    Path("report/numbers_checks.tex").write_text("\n".join(lines) + "\n")
    plot_results(FIGURES / "arxiv_results.pdf")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
