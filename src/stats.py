import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import scipy as sc
from matplotlib.figure import Figure

def accuracy(correct):
    if len(correct) == 0:
        raise ValueError("the list is empty")
    return np.mean(correct)

def mcnemar(correct_a, correct_b):
    if len(correct_a) != len(correct_b):
        raise ValueError("the two lists are not the same length")
    if not (np.isin(correct_a, [0, 1]).all() and np.isin(correct_b, [0, 1]).all()):
        raise ValueError("inputs must be binary arrays")
    correct_a, correct_b = np.asarray(correct_a, dtype=int), np.asarray(correct_b, dtype=int)
    n = len(correct_a)
    l = np.zeros(n, dtype=int)
    l[correct_a+correct_b == 1] = 1
    b = np.sum(np.maximum(0,l-correct_b))
    c = np.sum(np.maximum(0,l-correct_a))
    if b+c == 0:
        p = 1
    else:
        p = sc.stats.binomtest(b, b + c, 0.5).pvalue
    return b, c, n, p

def bootstrap_ci(correct, n_boot, seed):
    if n_boot <= 0:
        raise ValueError("number of bootstraps must be larger than 0")
    correct = np.array(correct)
    n = len(correct)
    est = accuracy(correct)
    rng = np.random.default_rng(seed)
    ints = rng.integers(0, n, (n_boot, n))
    correct = correct[ints]
    accuracies = np.mean(correct, axis=1)
    lo, hi = np.percentile(accuracies, [2.5, 97.5])
    return est, lo, hi

def paired_bootstrap_diff(correct_a, correct_b, n_boot, seed):
    if len(correct_a) != len(correct_b):
        raise ValueError("the two lists are not the same length")
    # float, not int: seed-averaged correctness (1/3, 2/3) must not be truncated to 0
    correct_a, correct_b = np.asarray(correct_a, dtype=float), np.asarray(correct_b, dtype=float)
    diff, lo, hi = bootstrap_ci(correct_a-correct_b, n_boot, seed)
    return diff, lo, hi

def diff_of_diffs_bootstrap(clean_s, cond_s, clean_l, cond_l, n_boot, seed):
    if not len(clean_s) == len(cond_s) == len(clean_l) == len(cond_l):
        raise ValueError(f"the four arrays must have the same length, got "
                         f"{len(clean_s)}, {len(cond_s)}, {len(clean_l)}, {len(cond_l)}")
    clean_s, cond_s, clean_l, cond_l = (np.asarray(x, dtype=float) for x in (clean_s, cond_s, clean_l, cond_l))
    dd, lo, hi = bootstrap_ci(clean_s - cond_s - clean_l + cond_l, n_boot, seed)
    return dd, lo, hi



# =========================================================================== Part 2: data, paired by ID
#
# Seed handling (OPEN TEAM DECISION, see notes/stats_plan.md): effects and bootstrap CIs use each sentence's
# correctness averaged over the seeds of a condition; McNemar runs once per seed (it needs 0/1 values).

RESULT_COLUMNS = ["id", "model", "condition_id", "error_type", "location", "rate", "k",
                  "seed", "gold", "logp_pos", "logp_neg", "pred"]
MODEL_ORDER = ["qwen1.5b", "qwen3b"]          # small -> large (H4 compares the first two present)
MAIN_ERROR = "typo"                           # H1-H4 use character typos (PLAN §2)
RATE_LOCATIONS = ["review", "instruction"]    # H2 / H3 (same names as run.py)
COUNT_LOCATIONS = ["sentiment", "other"]      # H1


def holm(pvalues) -> np.ndarray:
    """Holm-adjusted p-values, returned in the input order."""
    p = np.asarray(pvalues, dtype=float)
    m = len(p)
    if m == 0:
        return p
    order = np.argsort(p)
    adjusted_sorted = np.maximum.accumulate((m - np.arange(m)) * p[order])
    adjusted = np.empty(m)
    adjusted[order] = np.minimum(adjusted_sorted, 1.0)
    return adjusted


def _check_result_file(df: pd.DataFrame, path: Path) -> None:
    """Raise unless one result file has the contract columns, one model/condition, a matching name, unique IDs."""
    missing = [c for c in RESULT_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"{path}: missing columns {missing}")
    for col in ("model", "condition_id"):
        if df[col].nunique() != 1:
            raise ValueError(f"{path}: column {col!r} should hold one value, found {list(df[col].unique())[:5]}")
    expected_name = f"{df['model'].iloc[0]}__{df['condition_id'].iloc[0]}.csv"
    if path.name != expected_name:
        raise ValueError(f"{path}: content says {expected_name}")
    if df["id"].duplicated().any():
        raise ValueError(f"{path}: duplicate IDs {sorted(df.loc[df['id'].duplicated(), 'id'])[:10]}")
    for col in ("gold", "pred"):
        if df[col].isna().any():
            raise ValueError(f"{path}: empty cells in {col!r}")


def load_results(results_dir) -> pd.DataFrame:
    """All results_dir/*.csv (top level only: pilot/, debug/, corruptions/ are ignored), plus a 0/1 `correct` column."""
    paths = sorted(Path(results_dir).glob("*.csv"))
    if not paths:
        raise FileNotFoundError(f"no result CSVs in {results_dir}")
    frames = []
    for path in paths:
        df = pd.read_csv(path, dtype={"k": "Int64", "seed": "Int64"})
        _check_result_file(df, path)
        frames.append(df)
    out = pd.concat(frames, ignore_index=True)
    out["correct"] = (out["pred"] == out["gold"]).astype(int)
    return out


def _match(col: pd.Series, value) -> np.ndarray:
    """Boolean mask: col equals value, where None means 'empty cell' (clean has no rate / k / seed)."""
    if value is None:
        return col.isna().to_numpy()
    if col.dtype.kind == "f":
        return np.isclose(col.to_numpy(dtype=float, na_value=np.nan), value)
    return (col == value).fillna(False).to_numpy(dtype=bool)


def _condition_mask(df: pd.DataFrame, model: str, error_type: str, location: str, rate=None, k=None) -> np.ndarray:
    """Boolean mask for one model x condition, all seeds."""
    return ((df["model"] == model).to_numpy() & (df["error_type"] == error_type).to_numpy()
            & (df["location"] == location).to_numpy() & _match(df["rate"], rate) & _match(df["k"], k))


def select(df: pd.DataFrame, model: str, error_type: str, location: str, rate=None, k=None, seed=None) -> pd.DataFrame:
    """Rows of one model x condition x seed (seed=None: the empty seed of clean)."""
    return df[_condition_mask(df, model, error_type, location, rate, k) & _match(df["seed"], seed)]


def correct_by_id(df: pd.DataFrame, model: str, error_type: str, location: str,
                  rate=None, k=None, seed=None) -> pd.Series:
    """0/1 correctness of one model x condition, indexed by sentence ID. Raises if the condition is absent."""
    rows = select(df, model, error_type, location, rate, k, seed)
    if rows.empty:
        raise ValueError(f"no results for {model} {error_type}/{location} rate={rate} k={k} seed={seed}")
    return rows.set_index("id")["correct"].sort_index()


def seeds_of(df: pd.DataFrame, model: str, error_type: str, location: str, rate=None, k=None) -> list:
    """Seeds present for one model x condition (excluding seed), sorted."""
    rows = df[_condition_mask(df, model, error_type, location, rate, k)]
    return sorted(int(s) for s in rows["seed"].dropna().unique())


def seed_runs(df: pd.DataFrame, model: str, error_type: str, location: str, rate=None, k=None) -> dict:
    """{seed: 0/1 correctness Series} for one model x condition. Clean gives {None: Series}."""
    if error_type == "none":
        return {None: correct_by_id(df, model, "none", "none")}
    seeds = seeds_of(df, model, error_type, location, rate, k)
    if not seeds:
        raise ValueError(f"no results for {model} {error_type}/{location} rate={rate} k={k}")
    return {s: correct_by_id(df, model, error_type, location, rate, k, s) for s in seeds}


def seed_mean(runs: dict) -> pd.Series:
    """Per-sentence correctness averaged over seeds. Raises if the seeds don't cover the same IDs."""
    series = list(runs.values())
    _check_same_ids(*series)
    return pd.concat(series, axis=1).mean(axis=1)


def _check_same_ids(*series: pd.Series) -> None:
    """Raise unless every Series has the same set of IDs (index)."""
    first = set(series[0].index)
    for s in series[1:]:
        if set(s.index) != first:
            only_first, only_other = sorted(first - set(s.index)), sorted(set(s.index) - first)
            raise ValueError(f"ID sets differ: {len(only_first)} only in one ({only_first[:5]}), "
                             f"{len(only_other)} only in the other ({only_other[:5]})")


def paired(*series: pd.Series) -> tuple:
    """Numpy arrays aligned by sentence ID (never by row position). Raises if the ID sets differ."""
    _check_same_ids(*series)
    ids = sorted(series[0].index)
    return tuple(s.loc[ids].to_numpy(dtype=float) for s in series)


def present_values(df: pd.DataFrame, model: str, location: str, column: str) -> list:
    """Sorted distinct rates (or k values) of the main error type for one model x location."""
    rows = df[(df["model"] == model) & (df["error_type"] == MAIN_ERROR) & (df["location"] == location)]
    values = rows[column].dropna().unique()
    return sorted(float(v) if column == "rate" else int(v) for v in values)


def models_present(df: pd.DataFrame) -> list:
    """Models in the data, in MODEL_ORDER first, then any others alphabetically."""
    found = set(df["model"].unique())
    return [m for m in MODEL_ORDER if m in found] + sorted(found - set(MODEL_ORDER))


def _mcnemar_rows(hypothesis: str, model: str, comparison: str, runs_a: dict, runs_b: dict) -> list:
    """One McNemar test per seed present in both arms (A vs B)."""
    rows = []
    for s in sorted(set(runs_a) & set(runs_b), key=lambda x: -1 if x is None else x):
        a, b = paired(runs_a[s], runs_b[s])
        b_count, c_count, n, p = mcnemar(a, b)
        rows.append({"hypothesis": hypothesis, "model": model, "comparison": comparison,
                     "seed": s, "b": int(b_count), "c": int(c_count), "n": int(n), "p": float(p)})
    return rows


def _clean_runs_per_seed(clean: pd.Series, seeds) -> dict:
    """Clean has no seed: pair the same clean run with every seed of the other arm."""
    return {s: clean for s in seeds}


# =========================================================================== Part 3: one table per hypothesis
# Sign conventions: every difference is oriented so that a POSITIVE value supports the hypothesis.

def baseline_table(df: pd.DataFrame, n_boot: int, seed: int) -> pd.DataFrame:
    """Clean accuracy with CI, and the share of positive predictions (label bias), per model."""
    rows = []
    for model in models_present(df):
        clean = select(df, model, "none", "none")
        if clean.empty:
            continue
        acc, lo, hi = bootstrap_ci(clean["correct"].to_numpy(), n_boot, seed)
        rows.append({"model": model, "n": len(clean), "accuracy": acc, "acc_lo": lo, "acc_hi": hi,
                     "share_pred_positive": clean["pred"].mean(), "share_gold_positive": clean["gold"].mean()})
    return pd.DataFrame(rows)


def h3_tables(df: pd.DataFrame, n_boot: int, seed: int) -> tuple:
    """H3: accuracy per rate (0 = clean) and drop vs clean (clean - corrupted), per model x location."""
    rows, tests = [], []
    for model in models_present(df):
        if select(df, model, "none", "none").empty:
            print(f"[H3] skip {model}: no clean results")
            continue
        clean = correct_by_id(df, model, "none", "none")
        for location in RATE_LOCATIONS:
            rates = present_values(df, model, location, "rate")
            if not rates:
                continue
            acc, lo, hi = bootstrap_ci(clean.to_numpy(), n_boot, seed)
            rows.append({"model": model, "location": location, "rate": 0.0, "n": len(clean), "n_seeds": 1,
                         "accuracy": acc, "acc_lo": lo, "acc_hi": hi,
                         "drop": 0.0, "drop_lo": np.nan, "drop_hi": np.nan})
            for rate in rates:
                runs = seed_runs(df, model, MAIN_ERROR, location, rate=rate)
                mean = seed_mean(runs)
                c, m = paired(clean, mean)
                acc, lo, hi = bootstrap_ci(m, n_boot, seed)
                drop, d_lo, d_hi = paired_bootstrap_diff(c, m, n_boot, seed)
                rows.append({"model": model, "location": location, "rate": rate, "n": len(m),
                             "n_seeds": len(runs), "accuracy": acc, "acc_lo": lo, "acc_hi": hi,
                             "drop": drop, "drop_lo": d_lo, "drop_hi": d_hi})
                tests += _mcnemar_rows("H3", model, f"clean vs {location} {round(rate * 100)}%",
                                       _clean_runs_per_seed(clean, runs), runs)
    return pd.DataFrame(rows), tests


def h2_tables(df: pd.DataFrame, n_boot: int, seed: int) -> tuple:
    """H2: acc(instruction) - acc(review) at the same rate (positive = review errors hurt more)."""
    rows, tests = [], []
    for model in models_present(df):
        shared = sorted(set(present_values(df, model, "review", "rate"))
                        & set(present_values(df, model, "instruction", "rate")))
        for rate in shared:
            runs_i = seed_runs(df, model, MAIN_ERROR, "instruction", rate=rate)
            runs_r = seed_runs(df, model, MAIN_ERROR, "review", rate=rate)
            i, r = paired(seed_mean(runs_i), seed_mean(runs_r))
            diff, lo, hi = paired_bootstrap_diff(i, r, n_boot, seed)
            rows.append({"model": model, "rate": rate, "n": len(i), "n_seeds": len(set(runs_i) & set(runs_r)),
                         "acc_instruction": i.mean(), "acc_review": r.mean(),
                         "diff": diff, "diff_lo": lo, "diff_hi": hi})
            tests += _mcnemar_rows("H2", model, f"instruction vs review {round(rate * 100)}%", runs_i, runs_r)
    return pd.DataFrame(rows), tests


def h1_tables(df: pd.DataFrame, n_boot: int, seed: int) -> tuple:
    """H1: acc(other) - acc(sentiment) at the same k, matched subset (positive = sentiment errors hurt more)."""
    rows, tests = [], []
    for model in models_present(df):
        shared = sorted(set(present_values(df, model, "sentiment", "k"))
                        & set(present_values(df, model, "other", "k")))
        for k in shared:
            runs_o = seed_runs(df, model, MAIN_ERROR, "other", k=k)
            runs_s = seed_runs(df, model, MAIN_ERROR, "sentiment", k=k)
            o, s = paired(seed_mean(runs_o), seed_mean(runs_s))   # raises if the arms used different subsets
            acc_o, o_lo, o_hi = bootstrap_ci(o, n_boot, seed)
            acc_s, s_lo, s_hi = bootstrap_ci(s, n_boot, seed)
            diff, lo, hi = paired_bootstrap_diff(o, s, n_boot, seed)
            rows.append({"model": model, "k": k, "n": len(o), "n_seeds": len(set(runs_o) & set(runs_s)),
                         "acc_other": acc_o, "other_lo": o_lo, "other_hi": o_hi,
                         "acc_sentiment": acc_s, "sentiment_lo": s_lo, "sentiment_hi": s_hi,
                         "diff": diff, "diff_lo": lo, "diff_hi": hi})
            tests += _mcnemar_rows("H1", model, f"other vs sentiment k={k}", runs_o, runs_s)
    return pd.DataFrame(rows), tests


def h4_table(df: pd.DataFrame, n_boot: int, seed: int) -> pd.DataFrame:
    """H4: drop(small) - drop(large) per condition present for both models (positive = larger model more robust)."""
    models = models_present(df)
    if len(models) < 2:
        print("[H4] skip: needs two models")
        return pd.DataFrame()
    small, large = models[0], models[1]
    if select(df, small, "none", "none").empty or select(df, large, "none", "none").empty:
        print("[H4] skip: needs clean results for both models")
        return pd.DataFrame()
    clean_s, clean_l = correct_by_id(df, small, "none", "none"), correct_by_id(df, large, "none", "none")
    rows = []
    specs = [(loc, "rate", v) for loc in RATE_LOCATIONS
             for v in sorted(set(present_values(df, small, loc, "rate")) & set(present_values(df, large, loc, "rate")))]
    specs += [(loc, "k", v) for loc in COUNT_LOCATIONS
              for v in sorted(set(present_values(df, small, loc, "k")) & set(present_values(df, large, loc, "k")))]
    for location, kind, value in specs:
        cond = {"rate": value} if kind == "rate" else {"k": value}
        cond_s = seed_mean(seed_runs(df, small, MAIN_ERROR, location, **cond))
        cond_l = seed_mean(seed_runs(df, large, MAIN_ERROR, location, **cond))
        ids = cond_s.index      # H1 conditions use a subset: restrict both clean runs to it explicitly
        cs, ds, cl, dl = paired(clean_s.loc[ids], cond_s, clean_l.loc[ids], cond_l)
        dd, lo, hi = diff_of_diffs_bootstrap(cs, ds, cl, dl, n_boot, seed)
        rows.append({"small": small, "large": large, "location": location, kind: value, "n": len(cs),
                     "drop_small": cs.mean() - ds.mean(), "drop_large": cl.mean() - dl.mean(),
                     "dd": dd, "dd_lo": lo, "dd_hi": hi})
    return pd.DataFrame(rows)


def mcnemar_table(tests: list) -> pd.DataFrame:
    """All McNemar tests in one table, with Holm-adjusted p-values within each hypothesis."""
    table = pd.DataFrame(tests)
    if table.empty:
        return table
    table["p_holm"] = table.groupby("hypothesis")["p"].transform(lambda p: holm(p.to_numpy()))
    return table


# =========================================================================== Part 4: figures and CLI

SERIES_COLORS = {"review": "#257de0", "instruction": "#f47230",      # default palette slots 1 and 2
                 "sentiment": "#257de0", "other": "#f47230"}
TEXT, TEXT_SECONDARY, GRID = "#191919", "#666666", "#e5e5e5"


def _style_axis(ax) -> None:
    """Recessive axes: light y-grid, no top/right spines, secondary-ink ticks."""
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(TEXT_SECONDARY)
    ax.tick_params(colors=TEXT_SECONDARY, labelcolor=TEXT)


def plot_dose_response(h3: pd.DataFrame, path: Path) -> None:
    """H3 figure: accuracy vs error rate, one panel per model, one line per location, 95 % CI bars."""
    models = [m for m in models_present(h3) if m in set(h3["model"])]
    fig = Figure(figsize=(4.2 * len(models), 3.4), layout="constrained")
    axes = fig.subplots(1, len(models), sharey=True, squeeze=False)[0]
    for ax, model in zip(axes, models):
        for j, location in enumerate(RATE_LOCATIONS):
            rows = h3[(h3["model"] == model) & (h3["location"] == location)].sort_values("rate")
            if rows.empty:
                continue
            x = rows["rate"].to_numpy() * 100 + (j - 0.5) * 0.4      # small dodge so CI bars don't overlap
            y = rows["accuracy"].to_numpy()
            err = np.vstack([y - rows["acc_lo"].to_numpy(), rows["acc_hi"].to_numpy() - y])
            ax.errorbar(x, y, yerr=err, color=SERIES_COLORS[location], linewidth=1.5, marker="o", markersize=6,
                        elinewidth=1, capsize=3, label=location)
            ax.annotate(location, (x[-1], y[-1]), xytext=(6, 0), textcoords="offset points",
                        va="center", fontsize=9, color=TEXT)
        rates = sorted(set(h3.loc[h3["model"] == model, "rate"]))
        ax.set_xticks([r * 100 for r in rates], [f"{round(r * 100)}%" for r in rates])
        ax.set_xlim(-2, max(r * 100 for r in rates) + 6)
        ax.set_title(model, color=TEXT, fontsize=11)
        ax.set_xlabel("character-typo rate", color=TEXT)
        _style_axis(ax)
    axes[0].set_ylabel("accuracy (95 % CI)", color=TEXT)
    axes[0].legend(frameon=False, fontsize=9, loc="lower left")
    fig.savefig(path, dpi=200)


def plot_h1(h1: pd.DataFrame, path: Path) -> None:
    """H1 figure: accuracy with 95 % CI for sentiment vs other words at each k, one panel per model.

    Dots with CI whiskers rather than bars: accuracies sit far from 0, and bars must start at 0.
    """
    models = [m for m in models_present(h1) if m in set(h1["model"])]
    fig = Figure(figsize=(3.6 * len(models), 3.4), layout="constrained")
    axes = fig.subplots(1, len(models), sharey=True, squeeze=False)[0]
    for ax, model in zip(axes, models):
        rows = h1[h1["model"] == model].sort_values("k")
        for j, arm in enumerate(COUNT_LOCATIONS):
            x = rows["k"].to_numpy() + (j - 0.5) * 0.2
            y = rows[f"acc_{arm}"].to_numpy()
            err = np.vstack([y - rows[f"{arm}_lo"].to_numpy(), rows[f"{arm}_hi"].to_numpy() - y])
            ax.errorbar(x, y, yerr=err, color=SERIES_COLORS[arm], linestyle="none", marker="o", markersize=7,
                        elinewidth=1.2, capsize=3, label=f"{arm} words")
        ax.set_xticks(rows["k"].to_numpy(), [f"k = {k}" for k in rows["k"]])
        ax.set_xlim(rows["k"].min() - 0.6, rows["k"].max() + 0.6)
        ax.set_title(model, color=TEXT, fontsize=11)
        ax.set_xlabel("corrupted words per sentence", color=TEXT)
        _style_axis(ax)
    axes[0].set_ylabel("accuracy (95 % CI)", color=TEXT)
    axes[0].legend(frameon=False, fontsize=9, loc="lower left")
    fig.savefig(path, dpi=200)


def parse_args(argv=None) -> argparse.Namespace:
    """Read the command-line options."""
    parser = argparse.ArgumentParser(description="Tables and figures from results/*.csv")
    parser.add_argument("--results", default="results", help="folder with {model}__{condition_id}.csv")
    parser.add_argument("--out", default="report/figures", help="where tables (CSV) and figures (PNG) go")
    parser.add_argument("--n-boot", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=42, help="bootstrap seed (fixed so every number reproduces)")
    return parser.parse_args(argv)


def main(argv=None) -> None:
    """Load results, write one CSV per table, the McNemar table and the figures."""
    args = parse_args(argv)
    df = load_results(args.results)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    h3, t3 = h3_tables(df, args.n_boot, args.seed)
    h2, t2 = h2_tables(df, args.n_boot, args.seed)
    h1, t1 = h1_tables(df, args.n_boot, args.seed)
    tables = {"baseline": baseline_table(df, args.n_boot, args.seed), "h3": h3, "h2": h2, "h1": h1,
              "h4": h4_table(df, args.n_boot, args.seed), "mcnemar": mcnemar_table(t3 + t2 + t1)}
    for name, table in tables.items():
        if table.empty:
            print(f"{name}: no results yet, nothing written")
            continue
        table.to_csv(out / f"{name}.csv", index=False)
        print(f"{name}: {len(table)} rows -> {out / f'{name}.csv'}")
    if not h3.empty:
        plot_dose_response(h3, out / "h3_dose_response.png")
        print(f"figure -> {out / 'h3_dose_response.png'}")
    if not h1.empty:
        plot_h1(h1, out / "h1_sentiment_vs_other.png")
        print(f"figure -> {out / 'h1_sentiment_vs_other.png'}")


if __name__ == "__main__":
    main()
