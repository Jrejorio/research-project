"""Tests for Part 1 of src/stats.py.

Expected values are worked out by hand (see each docstring), not computed with the code under test.
Toy arrays: 1 = correct, 0 = wrong, one entry per sentence, already paired by ID.
"""

import numpy as np
import pytest

from src.stats import (
    accuracy,
    bootstrap_ci,
    diff_of_diffs_bootstrap,
    mcnemar,
    paired_bootstrap_diff,
)

N_BOOT = 2000


def make_pairs(n_10: int, n_01: int, n_11: int, n_00: int) -> tuple[np.ndarray, np.ndarray]:
    """Arrays A, B with n_10 pairs (A right, B wrong), n_01 (A wrong, B right), n_11 both right, n_00 both wrong."""
    a = [1] * n_10 + [0] * n_01 + [1] * n_11 + [0] * n_00
    b = [0] * n_10 + [1] * n_01 + [1] * n_11 + [0] * n_00
    return np.array(a), np.array(b)


# --------------------------------------------------------------------------- accuracy

def test_accuracy_simple():
    """3 right out of 4 -> 0.75."""
    assert accuracy(np.array([1, 0, 1, 1])) == pytest.approx(0.75)


def test_accuracy_empty_raises():
    with pytest.raises(ValueError):
        accuracy(np.array([]))


# --------------------------------------------------------------------------- mcnemar

def test_mcnemar_hand_computed():
    """b = 8, c = 2: exact two-sided p = 2 * (C(10,0) + C(10,1) + C(10,2)) / 2^10 = 2 * 56 / 1024 = 0.109375.

    5 both-right and 3 both-wrong pairs are included: they must not change b, c or p.
    """
    a, b = make_pairs(n_10=8, n_01=2, n_11=5, n_00=3)
    b_count, c_count, n, p = mcnemar(a, b)
    assert (b_count, c_count, n) == (8, 2, 18)
    assert p == pytest.approx(0.109375)


def test_mcnemar_extreme():
    """b = 5, c = 0: exact two-sided p = 2 * (1/2)^5 = 0.0625."""
    a, b = make_pairs(n_10=5, n_01=0, n_11=10, n_00=4)
    b_count, c_count, _, p = mcnemar(a, b)
    assert (b_count, c_count) == (5, 0)
    assert p == pytest.approx(0.0625)


@pytest.mark.parametrize("n_11, n_00", [(0, 0), (50, 0), (0, 50), (100, 37)])
def test_mcnemar_concordant_pairs_ignored(n_11, n_00):
    """Adding concordant pairs (both right or both wrong) changes n but not b, c or p."""
    a, b = make_pairs(n_10=8, n_01=2, n_11=n_11, n_00=n_00)
    b_count, c_count, n, p = mcnemar(a, b)
    assert (b_count, c_count, n) == (8, 2, 10 + n_11 + n_00)
    assert p == pytest.approx(0.109375)


def test_mcnemar_identical_arms():
    """No discordant pairs: b = c = 0 and p = 1 (no evidence of a difference)."""
    a = np.array([1, 0, 1, 1, 0])
    b_count, c_count, n, p = mcnemar(a, a.copy())
    assert (b_count, c_count, n) == (0, 0, 5)
    assert p == 1


def test_mcnemar_symmetry():
    """Swapping A and B swaps b and c and keeps p."""
    a, b = make_pairs(n_10=7, n_01=3, n_11=4, n_00=2)
    b1, c1, _, p1 = mcnemar(a, b)
    b2, c2, _, p2 = mcnemar(b, a)
    assert (b2, c2) == (c1, b1)
    assert p2 == pytest.approx(p1)


def test_mcnemar_accepts_lists_and_bools():
    """Lists and boolean arrays (pred == gold gives booleans) give the same result as int arrays."""
    a, b = make_pairs(n_10=8, n_01=2, n_11=5, n_00=3)
    expected = mcnemar(a, b)
    assert mcnemar(a.tolist(), b.tolist())[:3] == expected[:3]
    assert mcnemar(a.astype(bool), b.astype(bool))[:3] == expected[:3]


def test_mcnemar_length_mismatch_raises():
    with pytest.raises(ValueError):
        mcnemar(np.array([1, 0, 1]), np.array([1, 0]))


def test_mcnemar_non_binary_raises():
    """McNemar needs 0/1 values: seed-averaged values like 1/3 must raise, not be miscounted."""
    with pytest.raises(ValueError):
        mcnemar(np.array([1.0, 1 / 3, 0.0]), np.array([1, 0, 0]))


# --------------------------------------------------------------------------- bootstrap_ci

@pytest.mark.parametrize("value", [0, 1])
def test_bootstrap_ci_constant(value):
    """All values equal: every bootstrap draw is identical, so est = lo = hi = that value."""
    est, lo, hi = bootstrap_ci(np.full(50, value), N_BOOT, seed=0)
    assert est == lo == hi == value


def test_bootstrap_ci_reproducible():
    """Same seed -> identical CI; a different seed -> a different CI on mixed data.

    n = 497 on purpose: with small n (e.g. 50) every bootstrap accuracy is a multiple of 1/n, and the percentiles
    can land on the same values for every seed, which would make the second assert fail for no real reason.
    """
    x = np.array([1] * 300 + [0] * 197)
    assert bootstrap_ci(x, N_BOOT, seed=0) == bootstrap_ci(x, N_BOOT, seed=0)
    assert bootstrap_ci(x, N_BOOT, seed=0) != bootstrap_ci(x, N_BOOT, seed=1)


def test_bootstrap_ci_estimate_is_real_accuracy():
    """est is the accuracy of the real data (0.6 here), and it lies inside the CI."""
    x = np.array([1] * 30 + [0] * 20)
    est, lo, hi = bootstrap_ci(x, N_BOOT, seed=0)
    assert est == pytest.approx(0.6)
    assert lo <= est <= hi


def test_bootstrap_ci_matches_normal_approximation():
    """n = 500, accuracy 0.85: CI ~ 0.85 +/- 1.96 * sqrt(0.85 * 0.15 / 500) = 0.85 +/- 0.0313."""
    x = np.array([1] * 425 + [0] * 75)
    _, lo, hi = bootstrap_ci(x, 10_000, seed=0)
    half = 1.96 * np.sqrt(0.85 * 0.15 / 500)
    assert lo == pytest.approx(0.85 - half, abs=0.005)
    assert hi == pytest.approx(0.85 + half, abs=0.005)


def test_bootstrap_ci_accepts_lists_and_bools():
    x = np.array([1] * 30 + [0] * 20)
    expected = bootstrap_ci(x, N_BOOT, seed=0)
    assert bootstrap_ci(x.tolist(), N_BOOT, seed=0) == expected
    assert bootstrap_ci(x.astype(bool), N_BOOT, seed=0) == expected


def test_bootstrap_ci_bad_n_boot_raises():
    with pytest.raises(ValueError):
        bootstrap_ci(np.array([1, 0, 1]), 0, seed=0)


# --------------------------------------------------------------------------- paired_bootstrap_diff

def test_paired_diff_identical_arms():
    """A == B: every per-sentence difference is 0, so diff = lo = hi = 0."""
    a = np.array([1, 0, 1, 1, 0, 1])
    assert paired_bootstrap_diff(a, a.copy(), N_BOOT, seed=0) == (0, 0, 0)


def test_paired_diff_all_right_vs_all_wrong():
    """A all right, B all wrong: every difference is 1, so diff = lo = hi = 1."""
    assert paired_bootstrap_diff(np.ones(40), np.zeros(40), N_BOOT, seed=0) == (1, 1, 1)


def test_paired_diff_hand_computed_estimate():
    """Toy table: d = A - B = [0, +1, 0, +1, -1] -> diff = 1/5 = 0.2."""
    a = np.array([1, 1, 0, 1, 0])
    b = np.array([1, 0, 0, 0, 1])
    diff, lo, hi = paired_bootstrap_diff(a, b, N_BOOT, seed=0)
    assert diff == pytest.approx(0.2)
    assert lo <= diff <= hi


def test_paired_diff_swap_negates():
    """Swapping A and B gives (-diff, -hi, -lo) with the same seed."""
    a, b = make_pairs(n_10=12, n_01=5, n_11=20, n_00=8)
    diff, lo, hi = paired_bootstrap_diff(a, b, N_BOOT, seed=3)
    diff2, lo2, hi2 = paired_bootstrap_diff(b, a, N_BOOT, seed=3)
    assert diff2 == pytest.approx(-diff)
    assert lo2 == pytest.approx(-hi)
    assert hi2 == pytest.approx(-lo)


def test_paired_diff_equals_bootstrap_of_differences():
    """The shortcut: pairing = bootstrapping the per-sentence difference A - B with the same draws."""
    a, b = make_pairs(n_10=12, n_01=5, n_11=20, n_00=8)
    assert paired_bootstrap_diff(a, b, N_BOOT, seed=5) == bootstrap_ci(a - b, N_BOOT, seed=5)


def test_paired_diff_narrower_than_unpaired():
    """Shared difficulty cancels in the paired CI: it must be narrower than resampling A and B separately."""
    a, b = make_pairs(n_10=8, n_01=2, n_11=60, n_00=30)
    _, lo, hi = paired_bootstrap_diff(a, b, N_BOOT, seed=0)
    rng = np.random.default_rng(0)
    ia = rng.integers(0, len(a), (N_BOOT, len(a)))
    ib = rng.integers(0, len(b), (N_BOOT, len(b)))
    unpaired = a[ia].mean(axis=1) - b[ib].mean(axis=1)
    u_lo, u_hi = np.percentile(unpaired, [2.5, 97.5])
    assert (hi - lo) < (u_hi - u_lo)


def test_paired_diff_accepts_bools():
    a, b = make_pairs(n_10=8, n_01=2, n_11=5, n_00=3)
    expected = paired_bootstrap_diff(a, b, N_BOOT, seed=0)
    assert paired_bootstrap_diff(a.astype(bool), b.astype(bool), N_BOOT, seed=0) == expected


@pytest.mark.parametrize("len_b", [1, 2, 4])
def test_paired_diff_length_mismatch_raises(len_b):
    """Length 1 matters most: numpy would broadcast it silently."""
    with pytest.raises(ValueError):
        paired_bootstrap_diff(np.array([1, 0, 1]), np.ones(len_b), N_BOOT, seed=0)


# --------------------------------------------------------------------------- diff_of_diffs_bootstrap

def test_dd_identical_models():
    """Both models behave the same: the drops are equal, so dd = lo = hi = 0."""
    clean = np.array([1, 1, 0, 1, 1, 0])
    cond = np.array([1, 0, 0, 1, 0, 0])
    assert diff_of_diffs_bootstrap(clean, cond, clean, cond, N_BOOT, seed=0) == (0, 0, 0)


def test_dd_only_small_model_drops():
    """Small: all right -> all wrong (drop 1). Large: all right -> all right (drop 0). dd = lo = hi = 1."""
    ones, zeros = np.ones(30), np.zeros(30)
    assert diff_of_diffs_bootstrap(ones, zeros, ones, ones, N_BOOT, seed=0) == (1, 1, 1)


def test_dd_hand_computed_toy_table():
    """Toy table: d = [+1, 0, 0, 0, -1] -> dd = 0 (sentence 0 hurts only small, sentence 4 only large)."""
    clean_s = np.array([1, 1, 1, 0, 1])
    cond_s = np.array([0, 1, 0, 0, 1])
    clean_l = np.array([1, 1, 1, 1, 1])
    cond_l = np.array([1, 1, 0, 1, 0])
    dd, lo, hi = diff_of_diffs_bootstrap(clean_s, cond_s, clean_l, cond_l, N_BOOT, seed=0)
    assert dd == pytest.approx(0)
    assert lo <= dd <= hi


def test_dd_swap_models_negates():
    """Swapping the small and large model gives (-dd, -hi, -lo)."""
    rng = np.random.default_rng(42)
    clean_s, cond_s, clean_l, cond_l = (rng.integers(0, 2, 60) for _ in range(4))
    dd, lo, hi = diff_of_diffs_bootstrap(clean_s, cond_s, clean_l, cond_l, N_BOOT, seed=1)
    dd2, lo2, hi2 = diff_of_diffs_bootstrap(clean_l, cond_l, clean_s, cond_s, N_BOOT, seed=1)
    assert dd2 == pytest.approx(-dd)
    assert lo2 == pytest.approx(-hi)
    assert hi2 == pytest.approx(-lo)


def test_dd_equals_bootstrap_of_per_sentence_dd():
    """The shortcut: dd = bootstrap of d_i = (clean_s - cond_s) - (clean_l - cond_l), same draws."""
    rng = np.random.default_rng(7)
    clean_s, cond_s, clean_l, cond_l = (rng.integers(0, 2, 60) for _ in range(4))
    d = (clean_s - cond_s) - (clean_l - cond_l)
    assert diff_of_diffs_bootstrap(clean_s, cond_s, clean_l, cond_l, N_BOOT, seed=2) == bootstrap_ci(d, N_BOOT, seed=2)


def test_dd_accepts_bools():
    rng = np.random.default_rng(9)
    arrays = [rng.integers(0, 2, 40) for _ in range(4)]
    expected = diff_of_diffs_bootstrap(*arrays, N_BOOT, seed=0)
    assert diff_of_diffs_bootstrap(*(x.astype(bool) for x in arrays), N_BOOT, seed=0) == expected


@pytest.mark.parametrize("which", range(4))
def test_dd_length_mismatch_raises(which):
    """Any one of the four arrays with a different length (here length 1, which numpy would broadcast) raises."""
    arrays = [np.array([1, 0, 1, 1]) for _ in range(4)]
    arrays[which] = np.array([1])
    with pytest.raises(ValueError):
        diff_of_diffs_bootstrap(*arrays, N_BOOT, seed=0)


# =========================================================================== Parts 2-4

import pandas as pd

from src.stats import (
    h1_tables,
    h2_tables,
    h3_tables,
    h4_table,
    holm,
    load_results,
    main,
    mcnemar_table,
    paired,
    seed_mean,
    select,
)


def write_result(folder, model, cid, error_type, location, rate, k, seed, ids, wrong=()):
    """Write a synthetic result CSV: gold = 1 everywhere, pred = 0 on the `wrong` IDs."""
    ids = list(ids)
    df = pd.DataFrame({
        "id": ids, "model": model, "condition_id": cid, "error_type": error_type, "location": location,
        "rate": rate, "k": pd.array([k] * len(ids), dtype="Int64"), "seed": pd.array([seed] * len(ids), dtype="Int64"),
        "gold": 1, "logp_pos": -0.1, "logp_neg": -2.0, "pred": [0 if i in wrong else 1 for i in ids],
    })
    df.to_csv(folder / f"{model}__{cid}.csv", index=False)


IDS = range(10)          # 10 sentences
H1_IDS = range(6)        # H1 subset: sentences 0-5


@pytest.fixture
def toy_results(tmp_path):
    """A results folder with known answers (see the comments: every expected value is worked out by hand).

    qwen1.5b: clean all right; review r20 wrong on {0,1,2} (seeds 0, 1) and {0,1,2,3} (seed 2)
              -> mean acc (7 + 7 + 6) / 30 = 2/3, drop 1/3; instruction r20 wrong on {0} -> acc 0.9, drop 0.1;
              H1 k=1 on IDs 0-5: sentiment wrong {0,1} -> 4/6, other wrong {0} -> 5/6.
    qwen3b:   clean all right; review r20 wrong {0} -> drop 0.1; instruction r20 all right -> drop 0;
              H1 k=1: sentiment wrong {0} -> 5/6, other all right -> 1.
    """
    for model in ("qwen1.5b", "qwen3b"):
        write_result(tmp_path, model, "clean", "none", "none", None, None, None, IDS)
    for s in (0, 1, 2):
        review_wrong = {0, 1, 2} if s < 2 else {0, 1, 2, 3}
        write_result(tmp_path, "qwen1.5b", f"typo_review_r20_s{s}", "typo", "review", 0.2, None, s, IDS, review_wrong)
        write_result(tmp_path, "qwen1.5b", f"typo_instr_r20_s{s}", "typo", "instruction", 0.2, None, s, IDS, {0})
        write_result(tmp_path, "qwen1.5b", f"typo_sent_k1_s{s}", "typo", "sentiment", None, 1, s, H1_IDS, {0, 1})
        write_result(tmp_path, "qwen1.5b", f"typo_other_k1_s{s}", "typo", "other", None, 1, s, H1_IDS, {0})
        write_result(tmp_path, "qwen3b", f"typo_review_r20_s{s}", "typo", "review", 0.2, None, s, IDS, {0})
        write_result(tmp_path, "qwen3b", f"typo_instr_r20_s{s}", "typo", "instruction", 0.2, None, s, IDS)
        write_result(tmp_path, "qwen3b", f"typo_sent_k1_s{s}", "typo", "sentiment", None, 1, s, H1_IDS, {0})
        write_result(tmp_path, "qwen3b", f"typo_other_k1_s{s}", "typo", "other", None, 1, s, H1_IDS)
    return tmp_path


# --------------------------------------------------------------------------- holm

def test_holm_hand_computed():
    """p = [0.01, 0.04, 0.03], m = 3: sorted 0.01, 0.03, 0.04 -> 3*0.01, 2*0.03, 1*0.04 = 0.03, 0.06, 0.04
    -> running max 0.03, 0.06, 0.06 -> back in input order [0.03, 0.06, 0.06]."""
    np.testing.assert_allclose(holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])


def test_holm_caps_at_one_and_edge_cases():
    np.testing.assert_allclose(holm([0.6, 0.7]), [1.0, 1.0])
    np.testing.assert_allclose(holm([0.2]), [0.2])
    assert len(holm([])) == 0


# --------------------------------------------------------------------------- loading and pairing

def test_load_results_reads_top_level_only(toy_results):
    """Subfolders (pilot/, debug/, corruptions/) are ignored; `correct` = (pred == gold)."""
    (toy_results / "debug").mkdir()
    write_result(toy_results / "debug", "qwen1.5b", "clean", "none", "none", None, None, None, range(3))
    df = load_results(toy_results)
    assert len(df) == 2 * 10 + 2 * 3 * (10 + 10 + 6 + 6)
    clean = select(df, "qwen1.5b", "none", "none")
    assert len(clean) == 10 and clean["correct"].tolist() == [1] * 10


def test_load_results_raises_on_bad_files(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_results(tmp_path)
    write_result(tmp_path, "qwen1.5b", "clean", "none", "none", None, None, None, IDS)
    (tmp_path / "qwen1.5b__clean.csv").rename(tmp_path / "qwen1.5b__typo_review_r10_s0.csv")
    with pytest.raises(ValueError, match="content says"):
        load_results(tmp_path)


def test_load_results_raises_on_duplicate_ids(tmp_path):
    write_result(tmp_path, "qwen1.5b", "clean", "none", "none", None, None, None, [0, 1, 1])
    with pytest.raises(ValueError, match="duplicate"):
        load_results(tmp_path)


def test_select_tells_clean_from_seeded(toy_results):
    """seed=None selects the empty seed of clean, seed=0 selects seed 0 only."""
    df = load_results(toy_results)
    assert len(select(df, "qwen1.5b", "none", "none")) == 10
    assert len(select(df, "qwen1.5b", "typo", "review", rate=0.2, seed=0)) == 10
    assert len(select(df, "qwen1.5b", "typo", "review", rate=0.2)) == 0     # no seed given: none match


def test_paired_aligns_by_id_not_position():
    a = pd.Series([1, 0, 1], index=[3, 1, 2])
    b = pd.Series([0, 1, 1], index=[1, 2, 3])
    x, y = paired(a, b)
    np.testing.assert_array_equal(x, [0, 1, 1])     # IDs 1, 2, 3
    np.testing.assert_array_equal(y, [0, 1, 1])


def test_paired_raises_on_different_ids():
    with pytest.raises(ValueError, match="ID sets differ"):
        paired(pd.Series([1, 0], index=[0, 1]), pd.Series([1, 0], index=[0, 2]))


def test_seed_mean_hand_computed():
    """Seeds: [1,1,0], [1,0,0], [1,1,1] -> per sentence 3/3, 2/3, 1/3."""
    runs = {0: pd.Series([1, 1, 0]), 1: pd.Series([1, 0, 0]), 2: pd.Series([1, 1, 1])}
    np.testing.assert_allclose(seed_mean(runs).to_numpy(), [1, 2 / 3, 1 / 3])


# --------------------------------------------------------------------------- hypothesis tables

def test_h3_hand_computed(toy_results):
    """qwen1.5b review 20 %: mean acc 2/3, drop 1/3. McNemar clean vs seed 2: b = 4, c = 0, p = 2 / 2^4 = 0.125."""
    h3, tests = h3_tables(load_results(toy_results), 500, 0)
    row = h3[(h3["model"] == "qwen1.5b") & (h3["location"] == "review") & (h3["rate"] == 0.2)].iloc[0]
    assert row["accuracy"] == pytest.approx(2 / 3)
    assert row["drop"] == pytest.approx(1 / 3)
    assert row["n_seeds"] == 3
    assert row["drop_lo"] <= row["drop"] <= row["drop_hi"]
    t = [r for r in tests if r["model"] == "qwen1.5b" and r["comparison"] == "clean vs review 20%" and r["seed"] == 2][0]
    assert (t["b"], t["c"], t["n"]) == (4, 0, 10)
    assert t["p"] == pytest.approx(0.125)


def test_h2_hand_computed(toy_results):
    """qwen1.5b at 20 %: acc(instruction) - acc(review) = 0.9 - 2/3 = 7/30."""
    h2, _ = h2_tables(load_results(toy_results), 500, 0)
    row = h2[h2["model"] == "qwen1.5b"].iloc[0]
    assert row["diff"] == pytest.approx(7 / 30)


def test_h1_hand_computed(toy_results):
    """qwen1.5b k=1 on 6 sentences: acc(other) - acc(sentiment) = 5/6 - 4/6 = 1/6."""
    h1, tests = h1_tables(load_results(toy_results), 500, 0)
    row = h1[h1["model"] == "qwen1.5b"].iloc[0]
    assert row["n"] == 6
    assert row["diff"] == pytest.approx(1 / 6)
    assert {t["seed"] for t in tests if t["model"] == "qwen1.5b"} == {0, 1, 2}


def test_h1_raises_if_arms_use_different_subsets(toy_results):
    """The two H1 arms must cover the same sentences (CLAUDE.md invariant)."""
    write_result(toy_results, "qwen1.5b", "typo_other_k1_s0", "typo", "other", None, 1, 0, range(5), {0})
    with pytest.raises(ValueError, match="ID sets differ"):
        h1_tables(load_results(toy_results), 500, 0)


def test_h4_hand_computed(toy_results):
    """review 20 %: drop_small 1/3, drop_large 0.1 -> dd = 7/30.
    sentiment k=1 (clean restricted to IDs 0-5): drop_small 2/6, drop_large 1/6 -> dd = 1/6."""
    h4 = h4_table(load_results(toy_results), 500, 0)
    review = h4[h4["location"] == "review"].iloc[0]
    assert review["dd"] == pytest.approx(7 / 30)
    sentiment = h4[h4["location"] == "sentiment"].iloc[0]
    assert sentiment["n"] == 6
    assert sentiment["dd"] == pytest.approx(1 / 6)


def test_mcnemar_table_holm_within_hypothesis():
    tests = [{"hypothesis": "H1", "p": 0.01}, {"hypothesis": "H1", "p": 0.04}, {"hypothesis": "H1", "p": 0.03},
             {"hypothesis": "H2", "p": 0.2}]
    table = mcnemar_table(tests)
    np.testing.assert_allclose(table["p_holm"], [0.03, 0.06, 0.06, 0.2])


def test_main_writes_tables_and_figures(toy_results, tmp_path):
    out = tmp_path / "out"
    main(["--results", str(toy_results), "--out", str(out), "--n-boot", "200"])
    for name in ("baseline", "h1", "h2", "h3", "h4", "mcnemar"):
        assert (out / f"{name}.csv").exists(), name
    assert (out / "h3_dose_response.png").exists()
    assert (out / "h1_sentiment_vs_other.png").exists()
    baseline = pd.read_csv(out / "baseline.csv")
    assert baseline["accuracy"].tolist() == [1.0, 1.0]
