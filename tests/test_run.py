"""Tests for src/run.py. No model is loaded: scoring is replaced by a fake where needed."""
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

    def fake_load_model(name, device, dtype, instruction, review):
        loaded.append(name)
        return None, FakeTokenizer(), [0, 1]

    monkeypatch.setattr(run, "load_model", fake_load_model)
    monkeypatch.setattr(run, "render_prompt", lambda tok, messages: messages[-1]["content"])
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
