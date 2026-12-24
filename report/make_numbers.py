"""Write report/numbers.tex and report/tables.tex from report/figures/*.csv and results/.

Every number in the report comes from here: main.tex only uses \\R{key} and \\input{tables}.
Run from the repo root after `python -m src.stats`:  python -m report.make_numbers
"""
import json
from pathlib import Path

import pandas as pd

from src.run import INSTRUCTION, load_lexicon
from src.tagging import is_eligible, is_sentiment, normalize, tokenize

FIG = Path("report/figures")
RES = Path("results")
OUT_NUMBERS = Path("report/numbers.tex")
OUT_TABLES = Path("report/tables.tex")
MODELS = {"qwen1.5b": "1.5B", "qwen3b": "3B"}
RATES = [0.05, 0.10, 0.20]
SEEDS = [0, 1, 2]
ALPHA = 0.05

numbers: dict[str, str] = {}


def pts(x: float) -> str:
    """Fraction -> percentage points, 1 decimal (accuracies and differences), LaTeX minus sign."""
    s = f"{100 * x:.1f}"
    if s == "-0.0":
        s = "0.0"
    return s.replace("-", "$-$")


def ci(lo: float, hi: float) -> str:
    return f"[{pts(lo)}, {pts(hi)}]"


def put(key: str, value) -> None:
    if key in numbers:
        raise KeyError(f"duplicate key {key}")
    numbers[key] = str(value)


def mshort(model: str) -> str:
    return "small" if model == "qwen1.5b" else "large"


def rcode(rate: float) -> str:
    return str(round(rate * 100))


# ---------------------------------------------------------------- tables from stats.py
base = pd.read_csv(FIG / "baseline.csv")
h1 = pd.read_csv(FIG / "h1.csv")
h2 = pd.read_csv(FIG / "h2.csv")
h3 = pd.read_csv(FIG / "h3.csv")
h4 = pd.read_csv(FIG / "h4.csv")
mc = pd.read_csv(FIG / "mcnemar.csv")

for _, r in base.iterrows():
    m = mshort(r.model)
    put(f"base.{m}.acc", pts(r.accuracy))
    put(f"base.{m}.ci", ci(r.acc_lo, r.acc_hi))
    put(f"base.{m}.predpos", pts(r.share_pred_positive))
put("base.goldpos", pts(base.share_gold_positive.iloc[0]))
put("n.sst", int(base.n.iloc[0]))

for _, r in h3.iterrows():
    if r.rate == 0:
        continue
    key = f"h3.{mshort(r.model)}.{r.location}.{rcode(r.rate)}"
    put(key + ".acc", pts(r.accuracy))
    put(key + ".drop", pts(r["drop"]))
    put(key + ".dropci", ci(r.drop_lo, r.drop_hi))

for _, r in h2.iterrows():
    key = f"h2.{mshort(r.model)}.{rcode(r.rate)}"
    put(key + ".diff", pts(r["diff"]))
    put(key + ".ci", ci(r.diff_lo, r.diff_hi))

for _, r in h1.iterrows():
    key = f"h1.{mshort(r.model)}.k{r.k}"
    put(key + ".diff", pts(r["diff"]))
    put(key + ".ci", ci(r.diff_lo, r.diff_hi))
for k in (1, 2):
    put(f"n.h1.k{k}", int(h1.loc[h1.k == k, "n"].iloc[0]))

for _, r in h4.iterrows():
    tag = f"{r.location}.{rcode(r.rate)}" if pd.notna(r.rate) else f"{r.location}.k{int(r.k)}"
    put(f"h4.{tag}.dropsmall", pts(r.drop_small))
    put(f"h4.{tag}.droplarge", pts(r.drop_large))
    put(f"h4.{tag}.dd", pts(r.dd))
    put(f"h4.{tag}.ci", ci(r.dd_lo, r.dd_hi))
    if pd.isna(r.rate):   # H1 arms: drop vs clean on the H1 subset
        put(f"h1.{tag}.dropsmall", pts(r.drop_small))
        put(f"h1.{tag}.droplarge", pts(r.drop_large))

# McNemar: how many of the 3 seeds are significant after Holm (alpha 0.05)
mc["sig"] = mc.p_holm < ALPHA
put("mc.ntests", len(mc))
for hyp in ("H1", "H2", "H3"):
    put(f"mc.{hyp}.ntests", int((mc.hypothesis == hyp).sum()))
    put(f"mc.{hyp}.nsig", int(mc.loc[mc.hypothesis == hyp, "sig"].sum()))


def nsig(model: str, comparison: str) -> str:
    rows = mc[(mc.model == model) & (mc.comparison == comparison)]
    if len(rows) != len(SEEDS):
        raise ValueError(f"expected {len(SEEDS)} McNemar rows for {model} {comparison}, got {len(rows)}")
    return f"{int(rows.sig.sum())}/{len(rows)}"


# ---------------------------------------------------------------- corruption files
lexicon = load_lexicon()
sst_vocab = set()
for cid_file in (RES / "corruptions").glob("typo_review_r5_s0.csv"):
    for text in pd.read_csv(cid_file, keep_default_na=False).original:
        sst_vocab.update(normalize(w) for w in tokenize(text))


def read_corr(cid: str) -> pd.DataFrame:
    df = pd.read_csv(RES / "corruptions" / f"{cid}.csv", keep_default_na=False)
    df["changed"] = df.changed_indices.map(json.loads)
    return df


words_with_letter = []
for rate in RATES:
    n_changed, n_zero, n_sent, n_tot, n_real, n_words = [], [], 0, 0, 0, 0
    for s in SEEDS:
        df = read_corr(f"typo_review_r{rcode(rate)}_s{s}")
        n_changed.append(df.changed.map(len).mean())
        n_zero.append(int((df.changed.map(len) == 0).sum()))
        for orig, corr, idx in zip(df.original, df.corrupted, df.changed):
            ow, cw = tokenize(orig), tokenize(corr)
            for i in idx:
                n_tot += 1
                n_sent += is_sentiment(ow[i], lexicon)
                n_real += normalize(cw[i]) in sst_vocab
    if len(set(n_zero)) != 1:
        raise ValueError("unchanged-review count differs across seeds (should depend on length only)")
    put(f"corr.review.{rcode(rate)}.meanwords", f"{sum(n_changed) / len(n_changed):.1f}")
    put(f"corr.review.{rcode(rate)}.zero", n_zero[0])
    put(f"corr.review.{rcode(rate)}.sentshare", f"{100 * n_sent / n_tot:.0f}")
    put(f"corr.review.{rcode(rate)}.realword", f"{100 * n_real / n_tot:.1f}")

df0 = read_corr("typo_review_r5_s0")
lens = df0.original.map(lambda t: sum(any(c.isalpha() for c in w) for w in tokenize(t)))
put("corr.review.meanlen", f"{lens.mean():.1f}")
elig = df0.original.map(lambda t: sum(is_eligible(w) for w in tokenize(t)))
put("corr.review.meanelig", f"{elig.mean():.1f}")
sent = df0.original.map(lambda t: sum(is_eligible(w) and is_sentiment(w, lexicon) for w in tokenize(t)))
put("corr.review.meansent", f"{sent.mean():.1f}")

instr_words = tokenize(INSTRUCTION)
put("corr.instr.len", sum(any(c.isalpha() for c in w) for w in instr_words))
for rate in RATES:
    df = read_corr(f"typo_instr_r{rcode(rate)}_s0")
    counts = df.changed.map(len)
    if counts.nunique() != 1:
        raise ValueError("instruction: the number of changed words should be the same for every sentence")
    put(f"corr.instr.{rcode(rate)}.words", counts.iloc[0])

# real-word typos over every condition that touches the review (review, sent, other)
n_tot = n_real = 0
for f in sorted((RES / "corruptions").glob("typo_*.csv")):
    if f.name.startswith("typo_instr"):
        continue
    df = read_corr(f.stem)
    for corr, idx in zip(df.corrupted, df.changed):
        cw = tokenize(corr)
        for i in idx:
            n_tot += 1
            n_real += normalize(cw[i]) in sst_vocab
put("corr.realword.all", f"{100 * n_real / n_tot:.1f}")
put("corr.realword.n", n_tot)

# ---------------------------------------------------------------- exact ties (go to negative)
from src.stats import load_results  # noqa: E402

allres = load_results(RES)
ties = allres[allres.logp_pos == allres.logp_neg]
put("ties.n", len(ties))
put("ties.total", len(allres))
put("ties.clean", int((ties.condition_id == "clean").sum()))
put("ties.goldpos", int((ties.gold == 1).sum()))

# ---------------------------------------------------------------- flips: which way do errors push?
def result(model: str, cid: str) -> pd.DataFrame:
    return pd.read_csv(RES / f"{model}__{cid}.csv").set_index("id")


for model in MODELS:
    m = mshort(model)
    clean = result(model, "clean")
    to_neg = to_pos = 0
    pp = []
    for s in SEEDS:
        cond = result(model, f"typo_review_r20_s{s}")
        if set(cond.index) != set(clean.index):
            raise ValueError("ID sets differ")
        cond = cond.loc[clean.index]
        broke = (clean.pred == clean.gold) & (cond.pred != cond.gold)
        to_neg += int((broke & (clean.gold == 1)).sum())
        to_pos += int((broke & (clean.gold == 0)).sum())
        pp.append(cond.pred.mean())
    put(f"flip.{m}.review.20.toneg", to_neg)
    put(f"flip.{m}.review.20.topos", to_pos)
    put(f"flip.{m}.review.20.negshare", f"{100 * to_neg / (to_neg + to_pos):.0f}")
    put(f"flip.{m}.review.20.predpos", pts(sum(pp) / len(pp)))

# ---------------------------------------------------------------- Gate A pilots and label mass
import numpy as np  # noqa: E402
from src.stats import mcnemar  # noqa: E402

for folder, tag in (("pilot", "real"), ("pilot_standin", "standin")):
    clean = pd.read_csv(RES / folder / "qwen1.5b__clean.csv").set_index("id")
    cond = pd.read_csv(RES / folder / "qwen1.5b__typo_review_r20_s0.csv").set_index("id")
    if set(clean.index) != set(cond.index):
        raise ValueError(f"{folder}: ID sets differ")
    cond = cond.loc[clean.index]
    a, b = (clean.pred == clean.gold).astype(int), (cond.pred == cond.gold).astype(int)
    put(f"pilot.{tag}.n", len(clean))
    put(f"pilot.{tag}.clean", pts(a.mean()))
    put(f"pilot.{tag}.cond", pts(b.mean()))
    put(f"pilot.{tag}.drop", pts(a.mean() - b.mean()))
    put(f"pilot.{tag}.broke", int(((a == 1) & (b == 0)).sum()))
    put(f"pilot.{tag}.fixed", int(((a == 0) & (b == 1)).sum()))
    put(f"pilot.{tag}.p", f"{mcnemar(a.to_numpy(), b.to_numpy())[3]:.3f}")   # returns (b, c, n, p)

mass = []
for model in MODELS:
    c = pd.read_csv(RES / f"{model}__clean.csv")
    mass.append((np.exp(c.logp_pos) + np.exp(c.logp_neg)).min())
put("labelmass.min", f"{min(mass):.3f}")

# ---------------------------------------------------------------- write numbers.tex
lines = ["% Generated by report/make_numbers.py -- do not edit by hand."]
for key, value in numbers.items():
    lines.append(f"\\expandafter\\def\\csname R@{key}\\endcsname{{{value}}}")
OUT_NUMBERS.write_text("\n".join(lines) + "\n")

# ---------------------------------------------------------------- write tables.tex
T = ["% Generated by report/make_numbers.py -- do not edit by hand."]

# Table: rate-based conditions (H3, H2)
T += [r"\newcommand{\TableRate}{%",
      r"\begin{tabular}{@{}llrrrc@{}}", r"\toprule",
      r"Model & Rate & Drop review & Drop instr. & Review $-$ instr. & McN. \\", r"\midrule"]
for model, label in MODELS.items():
    for i, rate in enumerate(RATES):
        rv = h3[(h3.model == model) & (h3.location == "review") & (h3.rate == rate)].iloc[0]
        ins = h3[(h3.model == model) & (h3.location == "instruction") & (h3.rate == rate)].iloc[0]
        d = h2[(h2.model == model) & (h2.rate == rate)].iloc[0]
        pct = rcode(rate)
        name = label if i == 0 else ""
        T.append(f"{name} & {pct}\\,\\% & {pts(rv['drop'])} {ci(rv.drop_lo, rv.drop_hi)} & "
                 f"{pts(ins['drop'])} {ci(ins.drop_lo, ins.drop_hi)} & "
                 f"{pts(d['diff'])} {ci(d.diff_lo, d.diff_hi)} & "
                 f"{nsig(model, f'clean vs review {pct}%')}\\,/\\,{nsig(model, f'instruction vs review {pct}%')} \\\\")
    if model != list(MODELS)[-1]:
        T.append(r"\midrule")
T += [r"\bottomrule", r"\end{tabular}}", ""]

# Table: H1
T += [r"\newcommand{\TableHone}{%",
      r"\begin{tabular}{@{}lrrrrrc@{}}", r"\toprule",
      r"Model & $k$ & $n$ & Drop sent. & Drop other & Sent. $-$ other & McN. \\", r"\midrule"]
for model, label in MODELS.items():
    for i, k in enumerate((1, 2)):
        r = h1[(h1.model == model) & (h1.k == k)].iloc[0]
        ds = h4[(h4.location == "sentiment") & (h4.k == k)].iloc[0]
        do = h4[(h4.location == "other") & (h4.k == k)].iloc[0]
        col = "drop_small" if model == "qwen1.5b" else "drop_large"
        name = label if i == 0 else ""
        T.append(f"{name} & {k} & {int(r.n)} & {pts(ds[col])} & {pts(do[col])} & "
                 f"{pts(r['diff'])} {ci(r.diff_lo, r.diff_hi)} & {nsig(model, f'other vs sentiment k={k}')} \\\\")
T += [r"\bottomrule", r"\end{tabular}}", ""]

# Table: H4
T += [r"\newcommand{\TableHfour}{%",
      r"\begin{tabular}{@{}lrrr@{}}", r"\toprule",
      r"Condition & Drop 1.5B & Drop 3B & 1.5B $-$ 3B [95\,\% CI] \\", r"\midrule"]
for _, r in h4.iterrows():
    cond = (f"{r.location} {rcode(r.rate)}\\,\\%" if pd.notna(r.rate) else f"{r.location}, $k={int(r.k)}$")
    T.append(f"{cond} & {pts(r.drop_small)} & {pts(r.drop_large)} & {pts(r.dd)} {ci(r.dd_lo, r.dd_hi)} \\\\")
T += [r"\bottomrule", r"\end{tabular}}", ""]

OUT_TABLES.write_text("\n".join(T) + "\n")
print(f"{len(numbers)} numbers -> {OUT_NUMBERS}, tables -> {OUT_TABLES}")
for key, value in numbers.items():
    print(f"  {key} = {value}")
