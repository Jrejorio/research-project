"""Tests for src/run.py. No model is loaded: scoring is replaced by a fake where needed."""
import inspect
import json
import random
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import src.run as run
from src.run import (
    RESULT_COLUMNS, check_complete, condition_id, is_done, known_conditions, make_result_frame,
    parse_args, reviews_for, score_all, write_csv_atomic,
)

TOY = pd.DataFrame({
    "id": [42, 3, 17, 8, 99],                   # not sorted, not contiguous: pairing must be by ID
    "sentence": ["a good film .", "a bad film .", "good fun .", "dull and bad .", "good , very good ."],
    "gold": [1, 0, 1, 0, 1],
}, index=[10, 11, 12, 13, 14])                  # index != position, to catch .loc/.iloc mix-ups
TYPO = {"error_type": "typo", "location": "review", "rate": 0.10, "k": None, "seed": 1}


# ---------- condition_id ----------

@pytest.mark.parametrize("kwargs, expected", [
    (dict(error_type="none", location="none"), "clean"),
    (dict(error_type="typo", location="review", rate=0.10, seed=1), "typo_review_r10_s1"),
    (dict(error_type="typo", location="sentiment", k=2, seed=0), "typo_sent_k2_s0"),
    (dict(error_type="typo", location="other", k=1, seed=0), "typo_other_k1_s0"),
    (dict(error_type="grammar", location="instruction", rate=0.05, seed=3), "grammar_instr_r5_s3"),
    (dict(error_type="typo", location="review", rate=0.2, seed=0), "typo_review_r20_s0"),
    (dict(error_type="typo", location="review", rate=0.07, seed=0), "typo_review_r7_s0"),  # 0.07*100 = 7.000000000000001
    (dict(error_type="typo", location="sentiment", k=np.int64(2), seed=np.int64(0)), "typo_sent_k2_s0"),
])
def test_condition_id_valid(kwargs, expected):
    assert condition_id(**kwargs) == expected


@pytest.mark.parametrize("kwargs", [
    dict(error_type="typos", location="review", rate=0.1, seed=0),          # unknown error type
    dict(error_type="typo", location="reviews", rate=0.1, seed=0),          # unknown location
    dict(error_type="none", location="review", rate=0.1, seed=0),           # clean is all-or-nothing
    dict(error_type="typo", location="none", rate=0.1, seed=0),
    dict(error_type="none", location="none", seed=0),                       # clean takes no seed
    dict(error_type="none", location="none", rate=0.1),
    dict(error_type="typo", location="review", seed=0),                     # neither rate nor k
    dict(error_type="typo", location="review", rate=0.1, k=1, seed=0),      # both
    dict(error_type="typo", location="sentiment", rate=0.1, seed=0),        # rate on a count location
    dict(error_type="typo", location="review", k=1, seed=0),                # k on a rate location
    dict(error_type="grammar", location="sentiment", k=1, seed=0),          # no grammar on sentiment words
    dict(error_type="typo", location="review", rate=0.1),                   # missing seed
    dict(error_type="typo", location="review", rate=0.1, seed=-1),
    dict(error_type="typo", location="review", rate=0.1, seed=1.0),         # float seed
    dict(error_type="typo", location="review", rate=0.1, seed=True),        # bool is not an int here
    dict(error_type="typo", location="sentiment", k=0, seed=0),
    dict(error_type="typo", location="sentiment", k=2.0, seed=0),
    dict(error_type="typo", location="review", rate=0.0, seed=0),
    dict(error_type="typo", location="review", rate=10, seed=0),            # percent instead of fraction
    dict(error_type="typo", location="review", rate=0.125, seed=0),         # not a whole percent
])
def test_condition_id_invalid(kwargs):
    with pytest.raises(ValueError):
        condition_id(**kwargs)


def test_condition_ids_are_unique_over_the_design():
    conds = [dict(error_type="none", location="none")]
    for et in ("typo", "grammar"):
        for seed in range(3):
            for loc in ("review", "instruction"):
                conds += [dict(error_type=et, location=loc, rate=r, seed=seed) for r in (0.05, 0.10, 0.20)]
            locs = ("sentiment", "other") if et == "typo" else ("other",)
            conds += [dict(error_type=et, location=loc, k=k, seed=seed) for loc in locs for k in (1, 2)]
    ids = [condition_id(**c) for c in conds]
    assert len(set(ids)) == len(ids)


def test_known_conditions_keys_match_their_ids():
    for cid, cond in known_conditions().items():
        assert condition_id(**cond) == cid


# ---------- score_all (fake scorer) ----------

def fake_score_batch(model, tok, prompts, label_ids):
    """logp_pos = -1 if 'good' is in the prompt else -3; logp_neg the other way round."""
    has_good = np.array(["good" in p for p in prompts])
    return np.where(has_good, -1.0, -3.0), np.where(has_good, -3.0, -1.0)


def test_score_all_batches_and_keeps_order(monkeypatch):
    sizes = []

    def recording(model, tok, prompts, label_ids):
        sizes.append(len(prompts))
        return fake_score_batch(model, tok, prompts, label_ids)

    monkeypatch.setattr(run, "score_batch", recording)
    prompts = TOY["sentence"].tolist()
    pos, neg = score_all(None, None, [0, 1], prompts, batch_size=2)
    assert sizes == [2, 2, 1]                                     # last batch is partial, nothing dropped
    exp_pos, exp_neg = fake_score_batch(None, None, prompts, None)
    np.testing.assert_array_equal(pos, exp_pos)
    np.testing.assert_array_equal(neg, exp_neg)


@pytest.mark.parametrize("batch_size", [1, 3, 5, 16])
def test_score_all_batch_size_does_not_change_scores(monkeypatch, batch_size):
    monkeypatch.setattr(run, "score_batch", fake_score_batch)
    prompts = TOY["sentence"].tolist()
    ref = score_all(None, None, [0, 1], prompts, batch_size=1)
    got = score_all(None, None, [0, 1], prompts, batch_size=batch_size)
    np.testing.assert_array_equal(ref[0], got[0])
    np.testing.assert_array_equal(ref[1], got[1])


# ---------- make_result_frame ----------

def toy_frame(cond=run.CLEAN, model="qwen1.5b"):
    pos, neg = fake_score_batch(None, None, TOY["sentence"].tolist(), None)
    return make_result_frame(TOY, cond, model, pos, neg)


def test_result_frame_columns_and_types():
    df = toy_frame(TYPO)
    assert list(df.columns) == RESULT_COLUMNS
    assert str(df["k"].dtype) == "Int64" and str(df["seed"].dtype) == "Int64"
    assert df["rate"].tolist() == [0.10] * 5
    assert df["k"].isna().all() and (df["seed"] == 1).all()
    assert (df["condition_id"] == "typo_review_r10_s1").all()
    assert (df["error_type"] == "typo").all() and (df["location"] == "review").all()


def test_result_frame_clean_has_empty_rate_k_seed():
    df = toy_frame()
    assert (df["condition_id"] == "clean").all()
    assert df["rate"].isna().all() and df["k"].isna().all() and df["seed"].isna().all()


def test_result_frame_pairs_scores_with_ids_by_position():
    df = toy_frame()
    assert df["id"].tolist() == TOY["id"].tolist()
    assert df["gold"].tolist() == TOY["gold"].tolist()
    assert df["pred"].tolist() == [1, 0, 1, 0, 1]                 # 'good' sentences -> positive
    assert df["logp_pos"].tolist() == [-1.0, -3.0, -1.0, -3.0, -1.0]


def test_result_frame_length_mismatch_raises():
    with pytest.raises(ValueError):
        make_result_frame(TOY, run.CLEAN, "qwen1.5b", [-1.0] * 4, [-2.0] * 5)


def test_result_frame_csv_round_trip(tmp_path):
    df = toy_frame(TYPO)
    path = tmp_path / "x.csv"
    df.to_csv(path, index=False)
    back = pd.read_csv(path, dtype={"k": "Int64", "seed": "Int64"})
    assert list(back.columns) == RESULT_COLUMNS
    pd.testing.assert_frame_equal(back[["id", "gold", "pred", "k", "seed"]], df[["id", "gold", "pred", "k", "seed"]])
    np.testing.assert_allclose(back["logp_pos"], df["logp_pos"])


# ---------- check_complete ----------

IDS = TOY["id"].tolist()


def test_check_complete_accepts_a_good_frame():
    check_complete(toy_frame(), IDS)


@pytest.mark.parametrize("break_it, message", [
    (lambda d: d.iloc[1:], "missing"),
    (lambda d: pd.concat([d, d.iloc[[0]]]), "duplicate"),
    (lambda d: pd.concat([d, d.iloc[[0]].assign(id=1000)]), "unexpected"),  # one ID too many
    (lambda d: d.assign(logp_neg=d["logp_neg"].where(d["id"] != 3)), "empty"),
    (lambda d: d.assign(condition_id=["clean"] * 4 + ["typo_review_r10_s1"]), "one value"),
    (lambda d: d.assign(model=["qwen1.5b"] * 4 + ["qwen3b"]), "one value"),
])
def test_check_complete_rejects(break_it, message):
    with pytest.raises(ValueError, match=message):
        check_complete(break_it(toy_frame()), IDS)


def test_check_complete_rejects_duplicate_expected_ids():
    with pytest.raises(ValueError, match="duplicates"):
        check_complete(toy_frame(), IDS + [IDS[0]])


def test_check_complete_does_not_need_k_or_seed():
    check_complete(toy_frame(), IDS)                              # clean: k/seed all empty, still complete


# ---------- is_done / write_csv_atomic ----------

def test_is_done_missing_file(tmp_path):
    assert is_done(tmp_path / "nope.csv", IDS) is False


def test_is_done_complete_file(tmp_path):
    path = tmp_path / "qwen1.5b__clean.csv"
    write_csv_atomic(toy_frame(), path)
    assert is_done(path, IDS) is True


def test_is_done_incomplete_file_raises(tmp_path):
    path = tmp_path / "qwen1.5b__clean.csv"
    write_csv_atomic(toy_frame().iloc[:3], path)
    with pytest.raises(ValueError, match="delete it to rerun"):
        is_done(path, IDS)


def test_write_csv_atomic_creates_folders_and_leaves_no_tmp(tmp_path):
    path = tmp_path / "a" / "b" / "out.csv"
    write_csv_atomic(toy_frame(), path)
    assert path.exists()
    assert [p.name for p in path.parent.iterdir()] == ["out.csv"]


def test_write_csv_atomic_keeps_old_file_if_writing_fails(tmp_path, monkeypatch):
    path = tmp_path / "out.csv"
    write_csv_atomic(toy_frame(), path)
    before = path.read_bytes()

    def crash(self, target, *args, **kwargs):
        Path(target).write_text("id,model\n42,")                  # half-written, then the "crash"
        raise OSError("disk full")

    monkeypatch.setattr(pd.DataFrame, "to_csv", crash)
    with pytest.raises(OSError):
        write_csv_atomic(toy_frame(TYPO), path)
    assert path.read_bytes() == before                            # the real file never saw the partial write


# ---------- reviews_for ----------

def test_reviews_for_clean_returns_sentences_in_subset_order():
    assert reviews_for(run.CLEAN, TOY) == TOY["sentence"].tolist()


@pytest.mark.skipif("corruptions" in inspect.signature(run.reviews_for).parameters,
                    reason="replaced by the step 4 reviews_for tests")
def test_reviews_for_corrupted_not_implemented_yet():
    with pytest.raises(NotImplementedError):
        reviews_for(TYPO, TOY)


# ---------- parse_args ----------

def test_parse_args_basic():
    args = parse_args(["--model", "qwen3b", "--conditions", "clean", "typo_review_r10_s1"])
    assert args.model == "qwen3b" and args.conditions == ["clean", "typo_review_r10_s1"]
    assert args.batch_size == run.DEFAULT_BATCH_SIZE and args.limit is None and args.pilot is False


@pytest.mark.parametrize("argv", [
    ["--conditions", "clean"],                                          # no model
    ["--model", "qwen7b", "--conditions", "clean"],                     # unknown model
    ["--model", "qwen1.5b"],                                            # neither --conditions nor --pilot
    ["--model", "qwen1.5b", "--conditions", "clean", "--pilot"],        # both
    ["--model", "qwen1.5b", "--conditions", "clean", "--batch-size", "0"],
    ["--model", "qwen1.5b", "--conditions", "clean", "--limit", "0"],
])
def test_parse_args_rejects(argv):
    with pytest.raises(SystemExit):
        parse_args(argv)


# ---------- main (no model, no real data) ----------

class FakeTokenizer:
    pass


@pytest.fixture
def fake_env(tmp_path, monkeypatch):
    """Point main() at tmp_path, the toy data and the fake scorer; record whether a model was loaded."""
    loaded = []
    monkeypatch.setattr(run, "RESULTS_DIR", tmp_path)
    monkeypatch.setattr(run, "DEBUG_DIR", tmp_path / "debug")
    monkeypatch.setattr(run, "load_sst2", lambda path: TOY.reset_index(drop=True))
    monkeypatch.setattr(run, "pick_device", lambda: ("cpu", None))
    monkeypatch.setattr(run, "load_lexicon", lambda: TOY_LEXICON, raising=False)   # once main() needs it

    def fake_load_model(name, device, dtype, instruction, review):
        loaded.append(name)
        return None, FakeTokenizer(), [0, 1]

    monkeypatch.setattr(run, "load_model", fake_load_model)
    monkeypatch.setattr(run, "render_prompt", lambda tok, messages: " | ".join(m["content"] for m in messages))
    monkeypatch.setattr(run, "score_batch", fake_score_batch)
    return tmp_path, loaded


def test_main_writes_a_complete_clean_file(fake_env):
    out, loaded = fake_env
    run.main(["--model", "qwen1.5b", "--conditions", "clean", "--batch-size", "2"])
    path = out / "qwen1.5b__clean.csv"
    assert loaded == [run.MODELS["qwen1.5b"]]
    assert is_done(path, IDS)
    df = pd.read_csv(path).set_index("id")
    assert df.loc[[42, 3, 17, 8, 99], "pred"].tolist() == [1, 0, 1, 0, 1]   # paired by ID, not by row
    assert not list(out.glob("*.tmp"))


def test_main_skips_complete_files_without_loading_the_model(fake_env, capsys):
    out, loaded = fake_env
    run.main(["--model", "qwen1.5b", "--conditions", "clean"])
    loaded.clear()
    before = (out / "qwen1.5b__clean.csv").read_bytes()
    run.main(["--model", "qwen1.5b", "--conditions", "clean"])
    assert loaded == []                                               # nothing left to run -> no model load
    assert "skip clean" in capsys.readouterr().out
    assert (out / "qwen1.5b__clean.csv").read_bytes() == before


def test_main_raises_on_an_incomplete_file(fake_env):
    out, loaded = fake_env
    write_csv_atomic(toy_frame().iloc[:2], out / "qwen1.5b__clean.csv")
    with pytest.raises(ValueError, match="not complete"):
        run.main(["--model", "qwen1.5b", "--conditions", "clean"])
    assert loaded == []


def test_main_limit_writes_to_debug_with_the_first_ids(fake_env):
    out, _ = fake_env
    run.main(["--model", "qwen1.5b", "--conditions", "clean", "--limit", "2"])
    assert not (out / "qwen1.5b__clean.csv").exists()                 # the real results folder is untouched
    df = pd.read_csv(out / "debug" / "qwen1.5b__clean.csv")
    assert sorted(df["id"]) == [3, 8]                                 # the 2 smallest IDs


def test_main_rejects_unknown_conditions_before_loading(fake_env):
    _, loaded = fake_env
    with pytest.raises(ValueError, match="unknown condition"):
        run.main(["--model", "qwen1.5b", "--conditions", "clean", "typo_revew_r10_s0"])
    assert loaded == []


@pytest.mark.skipif(hasattr(run, "PILOT_CONDITIONS"), reason="pilot implemented: see the step 5 tests")
def test_main_pilot_not_implemented_yet(fake_env):
    with pytest.raises(NotImplementedError):
        run.main(["--model", "qwen1.5b", "--pilot"])


# ---------- the real SST-2 file (skipped if data/ is absent) ----------

SST2_PATH = Path("data/sst2/data") / f"{run.SST2_FILE}.parquet"


@pytest.mark.skipif(not SST2_PATH.exists(), reason="data/sst2 not downloaded")
def test_load_sst2_real_file():
    data = run.load_sst2(run.SST2_FILE)
    assert len(data) == 872
    assert {"id", "sentence", "gold"} <= set(data.columns)
    assert data["id"].is_unique
    assert set(data["gold"]) == {0, 1}
    assert data["sentence"].str.len().min() > 0


# ======================================================================================================
# Part 2 (notes/run_plan.md, steps 1-2). Each test is skipped until its function exists in run.py.
# ======================================================================================================

TOY_LEXICON = {"good", "bad", "dull", "fun"}


def needs(*names):
    """Skip the test until every named function exists in src/run.py."""
    missing = [n for n in names if not hasattr(run, n)]
    return pytest.mark.skipif(bool(missing), reason=f"not written yet: {', '.join(missing)}")


# TOY sentences under TOY_LEXICON (sentiment / other eligible words, 3+ letters, not protected):
#   42 "a good film ."        -> sentiment [good]          other [film]
#    3 "a bad film ."         -> sentiment [bad]           other [film]
#   17 "good fun ."           -> sentiment [good, fun]     other []
#    8 "dull and bad ."       -> sentiment [dull, bad]     other [and]
#   99 "good , very good ."   -> sentiment [good, good]    other [very]
H1_IDS = {1: {42, 3, 8, 99}, 2: set()}


# ---------- step 1: build_conditions ----------

@needs("build_conditions")
def test_build_conditions_starts_with_clean_and_ids_are_unique():
    conds = run.build_conditions()
    assert conds[0] == run.CLEAN
    ids = [condition_id(**c) for c in conds]                      # also validates every dict
    assert len(set(ids)) == len(ids)


@needs("build_conditions")
def test_build_conditions_typo_grid_matches_plan():
    typo = [c for c in run.build_conditions() if c["error_type"] == "typo"]
    rate = {(c["location"], c["rate"], c["seed"]) for c in typo if c["rate"] is not None}
    count = {(c["location"], c["k"], c["seed"]) for c in typo if c["k"] is not None}
    assert rate == {(loc, r, s) for loc in ("instruction", "review") for r in (0.05, 0.10, 0.20) for s in (0, 1, 2)}
    assert count == {(loc, k, s) for loc in ("sentiment", "other") for k in (1, 2) for s in (0, 1, 2)}
    assert len(typo) == 30


@needs("build_conditions")
def test_known_conditions_cover_the_grid():
    known = known_conditions()
    assert len(known) == len(run.build_conditions())
    for cid, cond in known.items():
        assert condition_id(**cond) == cid


# ---------- step 2: lexicon and subsets ----------

@needs("load_lexicon")
def test_load_lexicon_real():
    try:
        lex = run.load_lexicon()
    except LookupError:
        pytest.skip("nltk opinion_lexicon not downloaded")
    assert isinstance(lex, set) and len(lex) > 6000               # Hu & Liu: about 2000 positive + 4800 negative
    assert {"good", "bad", "wonderful", "boring"} <= lex
    assert "film" not in lex and "not" not in lex


@needs("NLTK_DATA_DIR")
def test_load_lexicon_adds_data_folder_once(monkeypatch):
    """The README installs the lexicon in data/nltk_data: NLTK must search there, and only one entry is added."""
    import nltk
    monkeypatch.setattr(nltk.data, "path", ["/somewhere/else"])          # restored after the test
    fake = types.SimpleNamespace(positive=lambda: ["good", "fun"], negative=lambda: ["bad", "good"])
    monkeypatch.setattr(run, "opinion_lexicon", fake)
    assert run.load_lexicon() == {"good", "fun", "bad"}
    run.load_lexicon()
    assert nltk.data.path == ["/somewhere/else", "data/nltk_data"]       # appended once, existing paths kept


@needs("h1_subset")
@pytest.mark.parametrize("k", [1, 2])
def test_h1_subset_toy(k):
    sub = run.h1_subset(TOY, k, TOY_LEXICON)
    assert set(sub["id"]) == H1_IDS[k]
    assert list(sub.columns) == list(TOY.columns)                 # same columns, nothing added or dropped
    assert sub["id"].is_unique


@needs("h1_subset")
def test_h1_subset_shrinks_as_k_grows():
    data = pd.DataFrame({"id": range(6), "gold": [1] * 6, "sentence": [
        "good film .", "good bad film plot .", "good bad dull film plot story .",
        "film plot .", "good bad .", "a fun , good movie with a dull plot ."]})
    sizes = [set(run.h1_subset(data, k, TOY_LEXICON)["id"]) for k in (1, 2, 3)]
    assert sizes[0] >= sizes[1] >= sizes[2]
    assert sizes == [{0, 1, 2, 5}, {1, 2, 5}, {2, 5}]


@needs("pilot_subset")
def test_pilot_subset():
    data = pd.DataFrame({"id": range(1000, 1500), "gold": [0, 1] * 250, "sentence": ["x"] * 500})
    a = run.pilot_subset(data, n=200, seed=0)
    assert len(a) == 200 and a["id"].is_unique
    assert set(a["id"]) <= set(data["id"])
    assert a["id"].is_monotonic_increasing                        # sorted by id
    pd.testing.assert_frame_equal(a, run.pilot_subset(data, n=200, seed=0))
    assert set(a["id"]) != set(run.pilot_subset(data, n=200, seed=1)["id"])


@needs("pilot_subset")
def test_pilot_subset_too_large_raises():
    with pytest.raises(ValueError):
        run.pilot_subset(TOY, n=len(TOY) + 1, seed=0)


@needs("subset_for", "h1_subset")
def test_subset_for():
    clean = run.subset_for(run.CLEAN, TOY, TOY_LEXICON)
    rate = run.subset_for(TYPO, TOY, TOY_LEXICON)
    assert set(clean["id"]) == set(rate["id"]) == set(TOY["id"])
    for k in (1, 2):
        arms = [dict(error_type="typo", location=loc, rate=None, k=k, seed=0) for loc in ("sentiment", "other")]
        sent, other = (set(run.subset_for(c, TOY, TOY_LEXICON)["id"]) for c in arms)
        assert sent == other == H1_IDS[k]                         # CLAUDE.md invariant: same subset for both H1 arms


@needs("pilot_subset")
def test_pilot_subset_sorted_even_if_data_is_not():
    data = pd.DataFrame({"id": range(500), "gold": [0, 1] * 250, "sentence": ["x"] * 500})
    shuffled = data.sample(frac=1, random_state=123)              # rows in random order
    a = run.pilot_subset(shuffled, n=200, seed=0)
    assert a["id"].is_monotonic_increasing


@needs("subset_for", "h1_subset", "build_conditions")
def test_main_skips_a_complete_h1_file(fake_env, capsys):
    """A complete count-condition file holds only the H1 subset: main() must see it as done, not as missing IDs."""
    out, loaded = fake_env
    cond = dict(error_type="typo", location="sentiment", rate=None, k=1, seed=0)
    sub = run.h1_subset(TOY, 1, TOY_LEXICON)
    pos, neg = fake_score_batch(None, None, sub["sentence"].tolist(), None)
    write_csv_atomic(make_result_frame(sub, cond, "qwen1.5b", pos, neg), out / "qwen1.5b__typo_sent_k1_s0.csv")
    run.main(["--model", "qwen1.5b", "--conditions", "typo_sent_k1_s0"])
    assert loaded == []
    assert "skip typo_sent_k1_s0" in capsys.readouterr().out


# ======================================================================================================
# Step 4 (notes/run_plan.md): corruption files. Most tests replace corrupt_text with a fake, so they check run.py's
# plumbing, not Clovis's corrupt(); two tests at the end of the corrupt_text section call the real corrupt().
# ======================================================================================================

REVIEW_COND = dict(error_type="typo", location="review", rate=0.10, k=None, seed=0)       # typo_review_r10_s0
INSTR_COND = dict(error_type="typo", location="instruction", rate=0.10, k=None, seed=0)   # typo_instr_r10_s0
SENT_COND = dict(error_type="typo", location="sentiment", rate=None, k=1, seed=0)        # typo_sent_k1_s0
CORRUPTION_COLUMNS = ["id", "original", "corrupted", "changed_indices"]


def fake_corrupt_text(text, cond, sentence_id):
    """Uppercase everything (so 'good' disappears) and tag the sentence: easy to recognise in a prompt."""
    return f"{text.upper()} <{sentence_id}>", list(range(len(text.split(" "))))


@pytest.fixture
def fake_corrupt(monkeypatch):
    """Replace corrupt_text with the fake; return the list of (text, cond, sentence_id, lexicon) calls.

    lexicon has no default on purpose: a caller that forgets to pass it gets a TypeError, as with the real one.
    """
    calls = []

    def recording(text, cond, sentence_id, lexicon):
        calls.append((text, dict(cond), sentence_id, lexicon))
        return fake_corrupt_text(text, cond, sentence_id)

    monkeypatch.setattr(run, "corrupt_text", recording, raising=False)
    return calls


def needs_arg(func_name, arg):
    """Skip until run.<func_name> takes the argument <arg>."""
    func = getattr(run, func_name, None)
    ok = func is not None and arg in inspect.signature(func).parameters
    return pytest.mark.skipif(not ok, reason=f"not written yet: {func_name}(..., {arg})")


# ---------- corrupt_text: what it passes to Clovis's corrupt() ----------

# Clovis's signature (branch cloclo, 2026-12-23). The fake below must keep the same parameters: checked by
# test_fake_corrupt_has_the_real_signature, so the fake can't drift away from the real function unnoticed.
CORRUPT_PARAMS = ["text", "location", "error_type", "lexicon", "rng", "rate", "k"]


@pytest.fixture
def fake_corrupt_module(monkeypatch):
    """Replace Clovis's corrupt() with a fake; return the list of calls it received (as dicts).

    Patched both as run.corrupt (import at the top of run.py) and in sys.modules (import inside corrupt_text),
    so the tests work wherever run.py imports it. The fake draws 64 bits from rng, to compare rng states.
    """
    calls = []

    def corrupt(text, location, error_type, lexicon, rng, rate=None, k=None):
        calls.append(dict(text=text, location=location, error_type=error_type, lexicon=lexicon, rng=rng,
                          rate=rate, k=k, draw=rng.getrandbits(64)))
        return text + " !", [0]

    module = types.ModuleType("src.corrupt")
    module.corrupt = corrupt
    monkeypatch.setitem(sys.modules, "src.corrupt", module)
    monkeypatch.setattr(run, "corrupt", corrupt, raising=False)
    return calls


def test_fake_corrupt_has_the_real_signature():
    from src.corrupt import corrupt
    assert list(inspect.signature(corrupt).parameters) == CORRUPT_PARAMS


@needs_arg("corrupt_text", "lexicon")
def test_corrupt_text_passes_the_condition_and_lexicon(fake_corrupt_module):
    out = run.corrupt_text("a good film .", REVIEW_COND, 42, TOY_LEXICON)
    assert out == ("a good film . !", [0])
    (call,) = fake_corrupt_module
    assert call["text"] == "a good film ."
    assert (call["location"], call["error_type"], call["rate"], call["k"]) == ("review", "typo", 0.10, None)
    assert call["lexicon"] is TOY_LEXICON                                 # the caller's lexicon, not a reloaded one
    run.corrupt_text("good fun .", SENT_COND, 17, TOY_LEXICON)
    assert (fake_corrupt_module[1]["location"], fake_corrupt_module[1]["k"]) == ("sentiment", 1)


@needs_arg("corrupt_text", "lexicon")
def test_corrupt_text_per_sentence_rng(fake_corrupt_module):
    """A fresh random.Random per call: same (condition seed, sentence) -> same draws; else different draws."""
    def draw_for(cond_seed, sentence_id):
        run.corrupt_text("a good film .", {**REVIEW_COND, "seed": cond_seed}, sentence_id, TOY_LEXICON)
        return fake_corrupt_module[-1]["draw"]

    run.corrupt_text("a good film .", REVIEW_COND, 42, TOY_LEXICON)
    assert type(fake_corrupt_module[-1]["rng"]) is random.Random          # not the random module, not a seed
    assert draw_for(0, 42) == draw_for(0, 42)                             # fresh rng each call, not a shared one
    assert len({draw_for(0, i) for i in range(872)}) == 872               # every sentence its own stream
    assert len({draw_for(s, 42) for s in (0, 1, 2)}) == 3                 # condition seeds give different streams


# The two tests below call Clovis's real corrupt(): they check that run.py and corrupt.py fit together.
LONG_REVIEW = "a good film with a great cast and a clever , funny script ."


@needs_arg("corrupt_text", "lexicon")
def test_corrupt_text_with_real_corrupt_is_deterministic():
    a = run.corrupt_text(LONG_REVIEW, {**REVIEW_COND, "rate": 0.20}, 42, TOY_LEXICON)
    assert a == run.corrupt_text(LONG_REVIEW, {**REVIEW_COND, "rate": 0.20}, 42, TOY_LEXICON)
    corrupted, changed = a
    assert corrupted != LONG_REVIEW and changed                           # 20 % of 11 words: at least 1 changed
    before, after = LONG_REVIEW.split(" "), corrupted.split(" ")
    assert [i for i, (x, y) in enumerate(zip(before, after)) if x != y] == list(changed)


@needs_arg("corrupt_text", "lexicon")
def test_corrupt_text_with_real_corrupt_uses_the_lexicon():
    """k = 1 on sentiment words: the changed word must be one of the lexicon words of the review."""
    lexicon = {"good", "great"}                                           # 'clever' and 'funny' left out on purpose
    sentiment_positions = {i for i, w in enumerate(LONG_REVIEW.split(" ")) if w in lexicon}
    for sentence_id in range(20):
        _, changed = run.corrupt_text(LONG_REVIEW, SENT_COND, sentence_id, lexicon)
        assert len(changed) == 1 and changed[0] in sentiment_positions


# ---------- corruption_path / make_corruptions ----------

@needs("corruption_path")
def test_corruption_path(tmp_path):
    assert run.corruption_path("typo_review_r10_s0", tmp_path) == tmp_path / "corruptions" / "typo_review_r10_s0.csv"


@needs("make_corruptions")
def test_make_corruptions_review(fake_corrupt):
    df = run.make_corruptions(REVIEW_COND, TOY, TOY_LEXICON)
    assert list(df.columns) == CORRUPTION_COLUMNS
    assert df["id"].tolist() == TOY["id"].tolist()                        # subset order, one row per id
    assert df["original"].tolist() == TOY["sentence"].tolist()
    assert df["corrupted"].tolist() == [fake_corrupt_text(s, None, i)[0] for s, i in zip(TOY["sentence"], TOY["id"])]
    for cell, sentence in zip(df["changed_indices"], TOY["sentence"]):
        assert isinstance(cell, str) and json.loads(cell) == list(range(len(sentence.split(" "))))
    assert [(text, sid) for text, _, sid, _ in fake_corrupt] == list(zip(TOY["sentence"], TOY["id"]))
    assert all(lexicon is TOY_LEXICON for *_, lexicon in fake_corrupt)    # the lexicon reaches corrupt_text


@needs("make_corruptions")
def test_make_corruptions_instruction(fake_corrupt):
    """Assumption 3: the instruction is corrupted once per sentence, with that sentence's id."""
    df = run.make_corruptions(INSTR_COND, TOY, TOY_LEXICON)
    assert (df["original"] == run.INSTRUCTION).all()
    assert df["corrupted"].is_unique                                      # one corrupted instruction per sentence
    assert [(text, sid) for text, _, sid, _ in fake_corrupt] == [(run.INSTRUCTION, i) for i in TOY["id"]]


@needs("make_corruptions")
def test_make_corruptions_clean_raises(fake_corrupt):
    with pytest.raises(ValueError):
        run.make_corruptions(run.CLEAN, TOY, TOY_LEXICON)
    assert fake_corrupt == []


# ---------- get_corruptions: build once, then reuse ----------

@needs("get_corruptions")
def test_get_corruptions_builds_then_reuses(tmp_path, fake_corrupt):
    first = run.get_corruptions(REVIEW_COND, TOY, tmp_path, TOY_LEXICON)
    path = tmp_path / "corruptions" / "typo_review_r10_s0.csv"
    assert path.exists() and not list(path.parent.glob("*.tmp"))
    assert len(fake_corrupt) == len(TOY)
    second = run.get_corruptions(REVIEW_COND, TOY, tmp_path, TOY_LEXICON)
    assert len(fake_corrupt) == len(TOY)                                  # reused: corrupt_text not called again
    for col in ("id", "original", "corrupted", "changed_indices"):
        assert second[col].tolist() == first[col].tolist()


@needs("get_corruptions")
def test_get_corruptions_incomplete_file_raises(tmp_path, fake_corrupt):
    run.get_corruptions(REVIEW_COND, TOY.iloc[:2], tmp_path, TOY_LEXICON)   # file for 2 sentences only
    with pytest.raises(ValueError):
        run.get_corruptions(REVIEW_COND, TOY, tmp_path, TOY_LEXICON)


@needs("get_corruptions")
def test_get_corruptions_returns_subset_order_even_if_file_is_not(tmp_path, fake_corrupt):
    """The file on disk is in reversed order: get_corruptions must hand back rows in subset order (by id)."""
    first = run.get_corruptions(REVIEW_COND, TOY, tmp_path, TOY_LEXICON)
    path = tmp_path / "corruptions" / "typo_review_r10_s0.csv"
    pd.read_csv(path, keep_default_na=False).iloc[::-1].to_csv(path, index=False)
    back = run.get_corruptions(REVIEW_COND, TOY, tmp_path, TOY_LEXICON)
    assert back["id"].tolist() == TOY["id"].tolist()
    assert back["corrupted"].tolist() == first["corrupted"].tolist()


@needs("get_corruptions")
def test_get_corruptions_round_trip_keeps_text_exactly(tmp_path, fake_corrupt):
    """pandas reads 'NA', 'null', 'nan', 'None'... as missing unless told not to (keep_default_na=False)."""
    odd = pd.DataFrame({"id": [1, 2, 3], "gold": [0, 1, 0], "sentence": ["NA", "null", "a , b , \"c\" ."]})
    run.get_corruptions(REVIEW_COND, odd, tmp_path, TOY_LEXICON)
    back = run.get_corruptions(REVIEW_COND, odd, tmp_path, TOY_LEXICON)   # read from the file
    assert back["original"].tolist() == odd["sentence"].tolist()


# ---------- reviews_for / instructions_for ----------

def toy_corruptions(cond):
    """Corruption table for TOY, in TOY order (get_corruptions guarantees subset order)."""
    rows = [(i, s, fake_corrupt_text(run.INSTRUCTION if cond["location"] == "instruction" else s, cond, i)[0], "[0]")
            for i, s in zip(TOY["id"], TOY["sentence"])]
    return pd.DataFrame(rows, columns=CORRUPTION_COLUMNS)


@needs_arg("reviews_for", "corruptions")
def test_reviews_for_with_corruptions():
    assert run.reviews_for(run.CLEAN, TOY) == TOY["sentence"].tolist()
    got = run.reviews_for(REVIEW_COND, TOY, toy_corruptions(REVIEW_COND))
    assert got == [fake_corrupt_text(s, None, i)[0] for s, i in zip(TOY["sentence"], TOY["id"])]
    assert run.reviews_for(INSTR_COND, TOY, toy_corruptions(INSTR_COND)) == TOY["sentence"].tolist()


@needs_arg("reviews_for", "corruptions")
def test_reviews_for_corrupted_without_corruptions_raises():
    with pytest.raises(ValueError):
        run.reviews_for(REVIEW_COND, TOY)


@needs("instructions_for")
def test_instructions_for():
    n = len(TOY)
    assert run.instructions_for(run.CLEAN, TOY) == [run.INSTRUCTION] * n
    assert run.instructions_for(REVIEW_COND, TOY, toy_corruptions(REVIEW_COND)) == [run.INSTRUCTION] * n
    got = run.instructions_for(INSTR_COND, TOY, toy_corruptions(INSTR_COND))
    assert got == [fake_corrupt_text(run.INSTRUCTION, None, i)[0] for i in TOY["id"]]
    with pytest.raises(ValueError):
        run.instructions_for(INSTR_COND, TOY)


# ---------- main end to end (fake model, fake corrupt) ----------

STEP4 = needs("corrupt_text", "corruption_path", "make_corruptions", "get_corruptions", "instructions_for")


@STEP4
@needs_arg("reviews_for", "corruptions")
def test_main_review_condition_shared_by_both_models(fake_env, fake_corrupt):
    out, loaded = fake_env
    for model in ("qwen1.5b", "qwen3b"):
        run.main(["--model", model, "--conditions", "typo_review_r10_s0"])
    assert len(fake_corrupt) == len(TOY)                                  # corrupted once, reused by the 2nd model
    assert all(lexicon is TOY_LEXICON for *_, lexicon in fake_corrupt)    # main's lexicon reaches corrupt_text
    assert (out / "corruptions" / "typo_review_r10_s0.csv").exists()
    for model in ("qwen1.5b", "qwen3b"):
        df = pd.read_csv(out / f"{model}__typo_review_r10_s0.csv")
        assert is_done(out / f"{model}__typo_review_r10_s0.csv", IDS)
        assert (df["pred"] == 0).all()                                    # 'good' was uppercased away -> scorer saw it


@STEP4
@needs_arg("reviews_for", "corruptions")
def test_main_instruction_condition_puts_corruption_in_system_message(fake_env, fake_corrupt, monkeypatch):
    out, _ = fake_env
    seen = []

    def recording(model, tok, prompts, label_ids):
        seen.extend(prompts)
        return fake_score_batch(model, tok, prompts, label_ids)

    monkeypatch.setattr(run, "score_batch", recording)
    run.main(["--model", "qwen1.5b", "--conditions", "typo_instr_r10_s0"])
    for prompt, (i, s) in zip(seen, zip(TOY["id"], TOY["sentence"])):
        system, user = prompt.split(" | ")
        assert system == fake_corrupt_text(run.INSTRUCTION, None, i)[0]   # this sentence's corrupted instruction
        assert user == s                                                  # review untouched
    df = pd.read_csv(out / "qwen1.5b__typo_instr_r10_s0.csv").set_index("id")
    assert df.loc[[42, 3, 17, 8, 99], "pred"].tolist() == [1, 0, 1, 0, 1]


@STEP4
@needs_arg("reviews_for", "corruptions")
def test_main_h1_condition_corrupts_only_the_subset(fake_env, fake_corrupt):
    out, _ = fake_env
    run.main(["--model", "qwen1.5b", "--conditions", "typo_sent_k1_s0"])
    corr = pd.read_csv(out / "corruptions" / "typo_sent_k1_s0.csv")
    assert set(corr["id"]) == H1_IDS[1]
    assert set(pd.read_csv(out / "qwen1.5b__typo_sent_k1_s0.csv")["id"]) == H1_IDS[1]


@STEP4
@needs_arg("reviews_for", "corruptions")
def test_main_limit_keeps_corruptions_in_debug(fake_env, fake_corrupt):
    out, _ = fake_env
    run.main(["--model", "qwen1.5b", "--conditions", "typo_review_r10_s0", "--limit", "2"])
    assert (out / "debug" / "corruptions" / "typo_review_r10_s0.csv").exists()
    assert not (out / "corruptions").exists()                             # real corruption files untouched


@STEP4
@needs_arg("reviews_for", "corruptions")
def test_main_skip_does_not_corrupt(fake_env, fake_corrupt):
    run.main(["--model", "qwen1.5b", "--conditions", "typo_review_r10_s0"])
    fake_corrupt.clear()
    run.main(["--model", "qwen1.5b", "--conditions", "typo_review_r10_s0"])
    assert fake_corrupt == []


# ======================================================================================================
# Step 5 (notes/run_plan.md): the Gate A pilot. Skipped until run.PILOT_CONDITIONS exists.
# ======================================================================================================

PILOT = needs("PILOT_CONDITIONS", "PILOT_N", "PILOT_SEED")


@PILOT
def test_pilot_constants():
    assert run.PILOT_CONDITIONS == ["clean", "typo_review_r20_s0"]
    assert (run.PILOT_N, run.PILOT_SEED) == (200, 0)
    assert all(c in known_conditions() for c in run.PILOT_CONDITIONS)


@PILOT
def test_main_pilot_writes_only_to_pilot_folder(fake_env, fake_corrupt, monkeypatch, capsys):
    out, loaded = fake_env
    monkeypatch.setattr(run, "PILOT_DIR", out / "pilot")
    monkeypatch.setattr(run, "PILOT_N", 3)                                # the toy data has 5 sentences
    run.main(["--model", "qwen1.5b", "--pilot"])
    expected = set(run.pilot_subset(TOY.reset_index(drop=True), n=3, seed=run.PILOT_SEED)["id"])
    for cid in run.PILOT_CONDITIONS:
        df = pd.read_csv(out / "pilot" / f"qwen1.5b__{cid}.csv")
        assert set(df["id"]) == expected                                  # both conditions on the same sentences
    assert (out / "pilot" / "corruptions" / "typo_review_r20_s0.csv").exists()
    assert not list(out.glob("*.csv")) and not (out / "corruptions").exists()   # real results untouched
    printed = capsys.readouterr().out
    assert "Gate A" in printed and "drop" in printed


@PILOT
def test_main_pilot_reports_drop_when_both_files_exist(fake_env, fake_corrupt, monkeypatch, capsys):
    out, loaded = fake_env
    monkeypatch.setattr(run, "PILOT_DIR", out / "pilot")
    monkeypatch.setattr(run, "PILOT_N", 3)
    run.main(["--model", "qwen1.5b", "--pilot"])
    capsys.readouterr()
    loaded.clear()
    run.main(["--model", "qwen1.5b", "--pilot"])                         # everything done: skip, still report
    assert loaded == []
    assert "Gate A" in capsys.readouterr().out


@PILOT
def test_pilot_and_limit_together_rejected():
    with pytest.raises(SystemExit):
        parse_args(["--model", "qwen1.5b", "--pilot", "--limit", "10"])
