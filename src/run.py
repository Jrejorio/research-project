import numbers
from datasets import load_dataset
import math
import numpy as np
from src.score import build_messages, load_model, predict, render_prompt, score_batch
import torch
import pandas as pd
import io
import argparse
import os
from pathlib import Path
import nltk
from nltk.corpus import opinion_lexicon
from src.tagging import has_enough_words, tokenize
import json
from src.corrupt import corrupt  
import random

MODELS = {"qwen1.5b": "Qwen/Qwen2.5-1.5B-Instruct", "qwen3b": "Qwen/Qwen2.5-3B-Instruct"}


INSTRUCTION = (
    "You are Qwen, created by Alibaba Cloud. You are a helpful assistant. "
    "Your task is sentiment classification. For each review we give you, decide if it's positive or negative. "
    "Your answer should be one word, either positive or negative."
)

SST2_FILE = "validation-00000-of-00001"   
RESULTS_DIR = Path("results")
PILOT_DIR = RESULTS_DIR / "pilot"         
DEBUG_DIR = RESULTS_DIR / "debug"
DEFAULT_BATCH_SIZE = 16

CLEAN = {"error_type": "none", "location": "none", "rate": None, "k": None, "seed": None}

PILOT_CONDITIONS = ["clean", "typo_review_r20_s0"]
PILOT_N = 200
PILOT_SEED = 0
GATE_A_MIN_DROP = 2.0      # accuracy points (PLAN §4): a smaller drop triggers the fallback

def load_sst2(path):
    sst2 = load_dataset("parquet", data_files=f"data/sst2/data/{path}.parquet")["train"]
    sst2 = sst2.to_pandas()
    sst2 = sst2.rename(columns={"idx": "id",
                                "label": "gold"})
    return sst2

def _check_int(name: str, value, minimum: int) -> None:
    """Raise unless value is an integer (not a bool) >= minimum."""
    if isinstance(value, bool) or not isinstance(value, numbers.Integral):
        raise ValueError(f"{name} must be an int, got {value!r}")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")


def _check_whole_percent(rate) -> None:
    """Raise unless rate is a fraction in (0, 1] that is a whole percentage (0.05 ok, 0.125 not)."""
    if isinstance(rate, bool) or not isinstance(rate, numbers.Real):
        raise ValueError(f"rate must be a number, got {rate!r}")
    if not 0 < rate <= 1:
        raise ValueError(f"rate must be a fraction in (0, 1], got {rate}")
    if abs(rate * 100 - round(rate * 100)) > 1e-9:
        raise ValueError(f"rate must be a whole percentage, got {rate}")


ERROR_TYPES = {"none", "typo", "grammar"}
LOCATION_CODES = {"instruction": "instr", "review": "review", "sentiment": "sent", "other": "other"}
RATE_LOCATIONS = {"instruction", "review"}  
COUNT_LOCATIONS = {"sentiment", "other"}   


def condition_id(error_type: str, location: str, rate=None, k=None, seed=None) -> str:
    """Build the condition ID, e.g. 'clean', 'typo_review_r10_s1', 'typo_sent_k2_s0'."""
    if error_type not in ERROR_TYPES:
        raise ValueError(f"unknown error_type {error_type!r}")
    if location != "none" and location not in LOCATION_CODES:
        raise ValueError(f"unknown location {location!r}")
    if (error_type == "none") != (location == "none"):
        raise ValueError(f"error_type and location must both be 'none' or both not, got {error_type!r}, {location!r}")
    if error_type == "none":
        if rate is not None or k is not None or seed is not None:
            raise ValueError(f"clean takes no rate, k or seed, got rate={rate!r}, k={k!r}, seed={seed!r}")
        return "clean"
    if (rate is None) == (k is None):
        raise ValueError(f"give exactly one of rate and k, got rate={rate!r}, k={k!r}")
    if rate is not None and location not in RATE_LOCATIONS:
        raise ValueError(f"rate is only for {sorted(RATE_LOCATIONS)}, got location {location!r}")
    if k is not None and location not in COUNT_LOCATIONS:
        raise ValueError(f"k is only for {sorted(COUNT_LOCATIONS)}, got location {location!r}")
    if error_type == "grammar" and location == "sentiment":
        raise ValueError("grammar errors are never applied to sentiment words")
    _check_int("seed", seed, minimum=0)
    if rate is not None:
        _check_whole_percent(rate)
        amount = f"r{int(round(rate * 100))}"
    else:
        _check_int("k", k, minimum=1)
        amount = f"k{k}"
    return f"{error_type}_{LOCATION_CODES[location]}_{amount}_s{seed}"

def score_all(model, tok, label_ids, prompts, batch_size):
    n = len(prompts)
    n_batches = math.ceil(n/batch_size)
    LOGP_POS, LOGP_NEG = [], []
    for i in range(n_batches):
        batch = prompts[i*batch_size:min(n,(i+1)*batch_size)]
        logp_pos, logp_neg = score_batch(model, tok, batch, label_ids)
        LOGP_POS.append(logp_pos)
        LOGP_NEG.append(logp_neg)
    logp_pos = np.concatenate(LOGP_POS)
    logp_neg = np.concatenate(LOGP_NEG)
    return logp_pos, logp_neg

RESULT_COLUMNS = ["id", "model", "condition_id", "error_type", "location", "rate", "k",
                  "seed", "gold", "logp_pos", "logp_neg", "pred"]


def make_result_frame(subset: pd.DataFrame, cond: dict, model_short: str, logp_pos, logp_neg) -> pd.DataFrame:
    """One row per sentence, columns in data-contract order. Scores are paired with subset rows by position."""
    logp_pos = np.asarray(logp_pos, dtype=float)
    logp_neg = np.asarray(logp_neg, dtype=float)
    n = len(subset)
    if len(logp_pos) != n or len(logp_neg) != n:
        raise ValueError(f"{n} sentences but {len(logp_pos)} logp_pos and {len(logp_neg)} logp_neg")
    cid = condition_id(**cond)  
    df = pd.DataFrame({
        "id": subset["id"].to_numpy(),         
        "model": model_short,
        "condition_id": cid,
        "error_type": cond["error_type"],
        "location": cond["location"],
        "rate": np.nan if cond["rate"] is None else float(cond["rate"]),
        "k": pd.array([cond["k"]] * n, dtype="Int64"),     
        "seed": pd.array([cond["seed"]] * n, dtype="Int64"),
        "gold": subset["gold"].to_numpy(),
        "logp_pos": logp_pos,
        "logp_neg": logp_neg,
        "pred": predict(logp_pos, logp_neg),
    })
    return df[RESULT_COLUMNS]


def check_complete(df: pd.DataFrame, expected_ids, filled_cols=("gold", "logp_pos", "logp_neg", "pred"),
                   single_value_cols=("model", "condition_id")) -> None:
    """Raise unless every expected ID appears exactly once, with no extra IDs and no empty required cells."""
    expected = set(expected_ids)
    if len(expected) != len(expected_ids):
        raise ValueError("expected_ids contains duplicates")
    dup = sorted(set(df.loc[df["id"].duplicated(), "id"]))
    if dup:
        raise ValueError(f"duplicate IDs: {dup[:10]} ({len(dup)} total)")
    found = set(df["id"])
    missing = sorted(expected - found)
    if missing:
        raise ValueError(f"missing IDs: {missing[:10]} ({len(missing)} total)")
    extra = sorted(found - expected)
    if extra:
        raise ValueError(f"unexpected IDs: {extra[:10]} ({len(extra)} total)")
    for col in filled_cols:
        n_empty = int(df[col].isna().sum())
        if n_empty:
            raise ValueError(f"column {col!r} has {n_empty} empty cells")
    for col in single_value_cols:
        values = df[col].unique()
        if len(values) != 1:
            raise ValueError(f"column {col!r} should hold one value, found {list(values)[:5]}")


def is_done(path: Path, expected_ids) -> bool:
    """False if the file is missing, True if it passes check_complete; raise if it exists but fails."""
    if not path.exists():
        return False
    df = pd.read_csv(path, dtype={"k": "Int64", "seed": "Int64"})
    try:
        check_complete(df, expected_ids)
    except ValueError as err:
        raise ValueError(f"{path} exists but is not complete ({err}). Inspect it, then delete it to rerun.") from err
    return True


def write_csv_atomic(df: pd.DataFrame, path: Path) -> None:
    """Write df to path via a temporary file in the same folder, so a crash never leaves a partial .csv."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp") 
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)


def pick_device() -> tuple:
    """GPU + fp16 if available (the real setup), else CPU + float32."""
    if torch.cuda.is_available():
        return "cuda", torch.float16
    return "cpu", torch.float32


def parse_args(argv=None) -> argparse.Namespace:
    """Read the command-line options (argv=None reads the real command line)."""
    parser = argparse.ArgumentParser(description="Score SST-2 conditions and write results/*.csv")
    parser.add_argument("--model", required=True, choices=list(MODELS), help="short model name")
    which = parser.add_mutually_exclusive_group(required=True)
    which.add_argument("--conditions", nargs="+", help="condition IDs to run, e.g. clean")
    which.add_argument("--pilot", action="store_true", help="Gate A pilot (PLAN §4), writes to results/pilot/")
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--limit", type=int, default=None,
                        help="debug: only the first N sentences by ID, writes to results/debug/")
    args = parser.parse_args(argv)
    if args.batch_size < 1:
        parser.error("--batch-size must be >= 1")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be >= 1")
    if args.pilot and args.limit is not None:           # store_true gives False, never None
        parser.error("--pilot already uses a fixed subset: don't combine it with --limit")
    return args

def build_conditions():
    conditions = [{"error_type": "none", "location": "none", "rate": None, "k": None, "seed": None}]
    for error_type in {"typo"}:
        for location in {"instruction", "review"}:
            for rate in {0.05, 0.10, 0.20}:
                for seed in {0, 1, 2}:
                    conditions.append({"error_type": error_type,
                                       "location": location,
                                       "rate": rate,
                                       "k": None,
                                       "seed": seed})
        for location in {"sentiment", "other"}:
            for k in {1, 2}:
                for seed in {0, 1, 2}:
                    conditions.append({"error_type": error_type,
                                        "location": location,
                                        "rate": None,
                                        "k": k,
                                        "seed": seed})
    return conditions

def known_conditions():
    return {condition_id(**c): c for c in build_conditions()}

NLTK_DATA_DIR = "data/nltk_data"          # where the README installs the lexicon (Colab uses ~/nltk_data)


def load_lexicon():
    """Hu & Liu opinion lexicon (positive + negative words) as one set."""
    if NLTK_DATA_DIR not in nltk.data.path:  # add it once, even if load_lexicon is called several times
        nltk.data.path.append(NLTK_DATA_DIR)
    positive, negative = opinion_lexicon.positive(), opinion_lexicon.negative()
    return set(positive + negative)

def h1_subset(data, k, lexicon):
    return data[[has_enough_words(tokenize(s), k, lexicon) for s in data["sentence"]]]

def pilot_subset(data, n=200, seed=0):
    if n > len(data):
        raise ValueError("n > len(data)")
    rng = np.random.default_rng(seed)                            
    chosen = rng.choice(data["id"].to_numpy(), size=n, replace=False)  
    mask = data["id"].isin(chosen)
    subset = data[mask]
    subset = subset.sort_values("id")
    return subset

def subset_for(cond, data, lexicon):
    if cond["error_type"] == "none":
        return data
    elif cond["rate"] is not None:
        return data
    else:
        return h1_subset(data, cond["k"], lexicon)

def corrupt_text(text: str, cond: dict, sentence_id: int, lexicon) -> tuple[str, list[int]]:
    """Corrupt one text for one condition; the only place run.py calls corrupt.py."""
    seed = int(cond["seed"] * 1000003 + int(sentence_id))
    rng = random.Random(seed)
    return corrupt(text, cond["location"], cond["error_type"], lexicon, rng=rng, rate=cond["rate"], k=cond["k"])

def corruption_path(cid, out_dir):
    return Path(out_dir / "corruptions" / f"{cid}.csv")

def make_corruptions(cond, subset, lexicon):
    if cond["error_type"] == "none":
        raise ValueError("can't corrupt with clean condition")
    if cond["location"] == "instruction":
        corr = [corrupt_text(INSTRUCTION, cond, sentence_id, lexicon)for text, sentence_id in zip(subset["sentence"], subset["id"])]
        return pd.DataFrame({"id": subset["id"],
                             "original": [INSTRUCTION]*len(subset),
                             "corrupted": [corr[i][0] for i in range(len(corr))],
                             "changed_indices": [json.dumps(corr[i][1]) for i in range(len(corr))]})
    else:
        corrupted = pd.DataFrame({"id": subset["id"],
                                    "original": subset["sentence"]})
        corr = [corrupt_text(text, cond, sentence_id, lexicon) for text, sentence_id in zip(subset["sentence"], subset["id"])]
        corrupted["corrupted"] = [corr[i][0] for i in range(len(corr))]
        corrupted["changed_indices"] = [json.dumps(corr[i][1]) for i in range(len(corr))]
    return corrupted

def get_corruptions(cond, subset, out_dir, lexicon):
    path = corruption_path(condition_id(**cond), out_dir) 
    if path.exists():
        corruptions = pd.read_csv(path, keep_default_na=False)
        check_complete(corruptions, subset["id"], filled_cols=("original", "corrupted", "changed_indices"), single_value_cols=())
        corruptions = corruptions.set_index("id").loc[subset["id"].tolist()].reset_index()
        return corruptions
    else:
        corruptions = make_corruptions(cond, subset, lexicon)
        write_csv_atomic(corruptions, path)
        return corruptions

def reviews_for(cond, subset, corruptions=None):
    if (cond["error_type"] != "none") and (corruptions is None):
        raise ValueError("corrupted condition but corruptions is None")
    if (cond["error_type"]  == "none") or (cond["location"] == "instruction"):
        reviews = subset["sentence"].tolist()
    elif cond["location"] in {"review", "sentiment", "other"}:
        reviews = corruptions["corrupted"].tolist()
    return reviews

def instructions_for(cond, subset, corruptions=None):
    if (cond["error_type"] != "none") and (corruptions is None):
        raise ValueError("corrupted condition but corruptions is None")
    if (cond["location"] == "instruction"):
        instructions = corruptions["corrupted"].tolist()
    elif (cond["location"] in {"review", "sentiment", "other"}) or (cond["error_type"] == "none"):
        instructions = [INSTRUCTION]*len(subset)
    return instructions

def main(argv=None) -> None:
    """Run the requested conditions for one model, skipping those already complete."""
    args = parse_args(argv)
    if INSTRUCTION is None:
        raise ValueError("INSTRUCTION is not set in run.py: agree on the fixed instruction first (PLAN §2)")
    cids = PILOT_CONDITIONS if args.pilot else args.conditions
    known = known_conditions()
    unknown = [c for c in cids if c not in known]
    if unknown:
        raise ValueError(f"unknown condition IDs: {unknown}. Known: {sorted(known)}")

    data = load_sst2(SST2_FILE)
    lexicon = load_lexicon()
    out_dir = RESULTS_DIR
    if args.limit is not None:
        data = data.sort_values("id").head(args.limit).reset_index(drop=True)
        out_dir = DEBUG_DIR
    if args.pilot:
        # Shrink the data itself: both pilot conditions are clean / rate-based, so subset_for() keeps all of it,
        # and the skip check, the corruption file and the scoring all use the same 200 sentences.
        data = pilot_subset(data, n=PILOT_N, seed=PILOT_SEED).reset_index(drop=True)
        out_dir = PILOT_DIR

    run_conditions(args, cids, known, data, lexicon, out_dir)
    if args.pilot:
        report_gate_a(out_dir, args.model)      # also when both files were already complete


def report_gate_a(out_dir: Path, model_short: str) -> None:
    """Print the Gate A line: clean accuracy minus corrupted accuracy on the pilot, paired by id."""
    clean_cid, corrupted_cid = PILOT_CONDITIONS
    clean = pd.read_csv(out_dir / f"{model_short}__{clean_cid}.csv").set_index("id")
    corrupted = pd.read_csv(out_dir / f"{model_short}__{corrupted_cid}.csv").set_index("id")
    if set(clean.index) != set(corrupted.index):
        raise ValueError("Gate A: the two pilot files don't cover the same sentence IDs")
    corrupted = corrupted.loc[clean.index]
    acc_clean = (clean["pred"] == clean["gold"]).mean()
    acc_corrupted = (corrupted["pred"] == corrupted["gold"]).mean()
    drop = 100 * (acc_clean - acc_corrupted)
    verdict = "fallback TRIGGERED (PLAN §5)" if drop < GATE_A_MIN_DROP else "no fallback"
    print(f"Gate A ({model_short}, n={len(clean)}): accuracy {clean_cid} {acc_clean:.3f}, "
          f"{corrupted_cid} {acc_corrupted:.3f}, drop {drop:.1f} points "
          f"(threshold {GATE_A_MIN_DROP:g}) -> {verdict}")


def run_conditions(args, cids, known, data, lexicon, out_dir) -> None:
    """Score each condition in cids whose CSV isn't complete yet; load the model only if something is left."""
    todo = []
    for cid in cids:
        path = out_dir / f"{args.model}__{cid}.csv"
        if is_done(path, subset_for(known[cid], data, lexicon)["id"].tolist()):
            print(f"skip {cid}: {path} is complete")
        else:
            todo.append((cid, path))
    if not todo:
        print("nothing to run")
        return

    device, dtype = pick_device()
    print(f"loading {MODELS[args.model]} on {device} ({dtype})")
    model, tok, label_ids = load_model(MODELS[args.model], device, dtype, INSTRUCTION, data["sentence"].iloc[0])

    for cid, path in todo:
        cond = known[cid]
        subset = subset_for(cond, data, lexicon)
        if cond["error_type"] == "none":
            corruptions = None
        else:
            corruptions = get_corruptions(cond, subset, out_dir, lexicon)
        prompts = [render_prompt(tok, build_messages(instruction, review)) for instruction, review in zip(instructions_for(cond, subset, corruptions), 
                                                                                                          reviews_for(cond, subset, corruptions))]
        logp_pos, logp_neg = score_all(model, tok, label_ids, prompts, args.batch_size)
        df = make_result_frame(subset, cond, args.model, logp_pos, logp_neg)
        check_complete(df, subset["id"].tolist())
        write_csv_atomic(df, path)
        acc = (df["pred"] == df["gold"]).mean()
        print(f"{cid}: {len(df)} rows -> {path} | accuracy {acc:.3f} | share predicted positive {df['pred'].mean():.3f}")

if __name__ == "__main__":
    main()
