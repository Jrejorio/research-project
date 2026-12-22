import numbers
from datasets import load_dataset
import math
import numpy as np
from score import score_batch, predict
import torch
import pandas as pd
import io

MODELS = {"qwen1.5b": "Qwen/Qwen2.5-1.5B-Instruct", "qwen3b": "Qwen/Qwen2.5-3B-Instruct"}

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
    logp_pos = torch.cat(LOGP_POS)
    logp_neg = torch.cat(LOGP_NEG)
    return logp_pos, logp_neg

def make_result_frame(subset, cond, model_short, logp_pos, logp_neg):
    df = pd.DataFrame({"id": subset["id"],
                       "model": model_short,
                       "condition_id": condition_id(**cond),
                       "error_type": cond["error_type"],
                       "location": cond["location"],
                       "rate": cond["rate"],
                       "k": cond["k"],
                       "seed": cond["seed"],
                       "gold": subset["gold"],
                       "logp_pos": logp_pos,
                       "logp_neg": logp_neg,
                       "pred": predict(logp_pos, logp_neg)})
    return df

"""
toy_subset = pd.DataFrame(
{"id": [3, 17, 42],
    "sentence": ["a charming , funny film .", "a dull mess .", "neither good nor bad ."],
    "gold": [1, 0, 0]},
index=[3, 17, 42],
)
toy_cond = {"error_type": "typo", "location": "review", "rate": 0.10, "k": None, "seed": 1}

# Made-up log-probs: row 0 pos > neg, row 1 pos < neg, row 2 a tie (ties go to negative).
toy_logp_pos = np.array([-0.2, -3.0, -0.7])
toy_logp_neg = np.array([-1.8, -0.1, -0.7])

df = make_result_frame(toy_subset, toy_cond, "qwen1.5b", toy_logp_pos, toy_logp_neg)
print(df)
"""