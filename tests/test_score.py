"""Tests for src/score.py.

Fast tests (tokenizer only, no model) run with `pytest -q`.
Model tests are marked `slow`: run them with `pytest -q -m slow`.
  - on a GPU: both models, fp16 (the real setup; this is the run that counts)
  - on CPU:   1.5B only, float32 (a quick debug loop; does not prove the fp16 tolerance)
"""

import numpy as np
import pytest
import torch
from transformers import AutoTokenizer

from src.score import (
    build_messages,
    label_token_ids,
    load_model,
    predict,
    render_prompt,
    score_batch,
)

MODELS = ["Qwen/Qwen2.5-1.5B-Instruct", "Qwen/Qwen2.5-3B-Instruct"]

# The real fixed instruction, so the model tests (label mass especially) check the prompt we actually use.
from src.run import INSTRUCTION  # noqa: E402

# Hand-written, SST-2 style (lowercase, space before punctuation). Not taken from the validation set.
OBVIOUS = [
    ("a wonderful , moving film with great performances .", 1),
    ("one of the best movies of the year .", 1),
    ("i loved every minute of it .", 1),
    ("a boring , painfully bad movie .", 0),
    ("the worst film i have seen in years .", 0),
    ("a dull , lifeless mess .", 0),
]

SHORT_REVIEW = "great ."
LONG_REVIEW = (
    "the plot wanders for most of its running time , and although the two leads do their best with "
    "a thin script , the film never finds a reason to exist beyond its admittedly lovely photography ."
)


def make_prompt(tokenizer, review: str) -> str:
    """Render the full chat prompt for one review."""
    return render_prompt(tokenizer, build_messages(INSTRUCTION, review))


def device_and_dtype() -> tuple[str, torch.dtype]:
    """GPU + fp16 if available (the real setup), else CPU + float32."""
    if torch.cuda.is_available():
        return "cuda", torch.float16
    return "cpu", torch.float32


def models_for_device() -> list[str]:
    """Both models on GPU. Only 1.5B on CPU (3B in float32 needs ~12 GB of RAM)."""
    return MODELS if torch.cuda.is_available() else MODELS[:1]


def as_numpy(x) -> np.ndarray:
    """Convert a tensor (any device) or array to a float64 numpy array."""
    if isinstance(x, torch.Tensor):
        return x.detach().float().cpu().numpy().astype(np.float64)
    return np.asarray(x, dtype=np.float64)


def score_np(model, tokenizer, label_ids, reviews: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Score a list of reviews in one batch and return numpy arrays."""
    prompts = [make_prompt(tokenizer, r) for r in reviews]
    logp_pos, logp_neg = score_batch(model, tokenizer, prompts, label_ids)
    return as_numpy(logp_pos), as_numpy(logp_neg)


# --------------------------------------------------------------------------- fixtures

@pytest.fixture(scope="module", params=MODELS)
def tokenizer(request):
    """Tokenizer only (no model weights), for each model."""
    return AutoTokenizer.from_pretrained(request.param)


@pytest.fixture(scope="module", params=models_for_device())
def loaded(request):
    """(model, tokenizer, label_ids) from load_model, loaded once per model."""
    device, dtype = device_and_dtype()
    return load_model(request.param, device, dtype, INSTRUCTION, SHORT_REVIEW)


# --------------------------------------------------------------------------- A. tokenizer only (fast)

def test_build_messages():
    """System = instruction, user = review, in that order, text unchanged."""
    review = "it 's a  strange , n't film ."  # odd spacing on purpose: must survive byte-identical
    messages = build_messages(INSTRUCTION, review)
    assert messages == [
        {"role": "system", "content": INSTRUCTION},
        {"role": "user", "content": review},
    ]


def test_render_prompt_ends_with_assistant_turn(tokenizer):
    """The prompt ends exactly where the answer starts, and contains instruction and review verbatim."""
    prompt = make_prompt(tokenizer, SHORT_REVIEW)
    assert prompt.endswith("<|im_start|>assistant\n")
    assert INSTRUCTION in prompt
    assert SHORT_REVIEW in prompt


def test_label_tokens_single_and_distinct(tokenizer):
    """CLAUDE.md invariant: the labels are single, distinct tokens, and decode back to the label words."""
    p_id, n_id = label_token_ids(tokenizer, INSTRUCTION, SHORT_REVIEW)
    assert p_id != n_id
    assert tokenizer.decode([p_id]) == "positive"
    assert tokenizer.decode([n_id]) == "negative"


@pytest.mark.parametrize("label", ["positive", "negative"])
@pytest.mark.parametrize("review", [SHORT_REVIEW, LONG_REVIEW])
def test_label_prefix_not_merged(tokenizer, label, review):
    """Appending the label does not change the prompt's own tokens (no BPE merge across the boundary)."""
    prompt = make_prompt(tokenizer, review)
    prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
    full_ids = tokenizer.encode(prompt + label, add_special_tokens=False)
    assert full_ids[: len(prompt_ids)] == prompt_ids
    assert len(full_ids) == len(prompt_ids) + 1


# --------------------------------------------------------------------------- B. predict (pure, fast)

def test_predict_toy_cases():
    """pos > neg -> 1, pos < neg -> 0, tie -> 0 (ties go to negative)."""
    logp_pos = np.array([-0.1, -2.0, -1.0])
    logp_neg = np.array([-2.0, -0.1, -1.0])
    assert list(predict(logp_pos, logp_neg)) == [1, 0, 0]


def test_predict_returns_ints():
    """Output has one integer per input (CSV contract: pred is int)."""
    logp_pos = np.array([-0.5, -3.0, -1.0, -0.2])
    logp_neg = np.array([-1.5, -0.3, -1.0, -0.9])
    out = np.asarray(predict(logp_pos, logp_neg))
    assert out.shape == logp_pos.shape
    assert np.issubdtype(out.dtype, np.integer)


# --------------------------------------------------------------------------- C. model tests (slow)

@pytest.mark.slow
def test_load_model_setup(loaded):
    """Eval mode, left padding, and the label ids returned match label_token_ids."""
    model, tok, label_ids = loaded
    assert model.training is False
    assert tok.padding_side == "left"
    assert tok.pad_token is not None
    assert tuple(label_ids) == label_token_ids(tok, INSTRUCTION, SHORT_REVIEW)


@pytest.mark.slow
def test_left_padding(loaded):
    """In a mixed-length batch the short row is padded at the front, and the last column is always real."""
    _, tok, _ = loaded
    prompts = [make_prompt(tok, LONG_REVIEW), make_prompt(tok, SHORT_REVIEW)]
    enc = tok(prompts, return_tensors="pt", add_special_tokens=False, padding=True)
    mask = enc["attention_mask"]
    assert mask[1, 0] == 0  # short row starts with padding
    assert bool((mask[:, -1] == 1).all())  # last position is a real token in every row


@pytest.mark.slow
def test_score_batch_output(loaded):
    """One finite log-prob per prompt, all <= 0, and p(pos) + p(neg) <= 1."""
    model, tok, label_ids = loaded
    reviews = [r for r, _ in OBVIOUS]
    logp_pos, logp_neg = score_np(model, tok, label_ids, reviews)
    for x in (logp_pos, logp_neg):
        assert x.shape == (len(reviews),)
        assert np.isfinite(x).all()
        assert (x <= 0).all()
    assert (np.exp(logp_pos) + np.exp(logp_neg) <= 1 + 1e-4).all()


# CLAUDE.md invariant (agreed 2026-12-23): within 1e-4 in float32; in fp16, same predictions and within 0.1.
# fp16 logits of size 16-64 are rounded in steps of 0.016-0.031 (np.spacing), so 1e-4 is out of reach in fp16.
ATOL = {torch.float32: 1e-4, torch.float16: 0.1}


def check_batched_vs_unbatched(model, tok, label_ids) -> None:
    """Assert batched and one-by-one scores agree (tolerance from the model's dtype) and give the same labels."""
    atol = ATOL[model.dtype]
    reviews = [SHORT_REVIEW, LONG_REVIEW, OBVIOUS[3][0]]          # mixed lengths -> real padding
    batch_pos, batch_neg = score_np(model, tok, label_ids, reviews)
    for i, review in enumerate(reviews):
        one_pos, one_neg = score_np(model, tok, label_ids, [review])
        assert abs(batch_pos[i] - one_pos[0]) < atol, f"logp_pos differs for review {i} ({model.dtype})"
        assert abs(batch_neg[i] - one_neg[0]) < atol, f"logp_neg differs for review {i} ({model.dtype})"
        assert predict(batch_pos[i:i + 1], batch_neg[i:i + 1])[0] == predict(one_pos, one_neg)[0], \
            f"prediction differs for review {i} ({model.dtype})"


@pytest.mark.slow
def test_batched_matches_unbatched(loaded):
    """Batched vs unbatched in the dtype of the run (fp16 on GPU, float32 on CPU)."""
    check_batched_vs_unbatched(*loaded)


@pytest.mark.slow
@pytest.mark.skipif(not torch.cuda.is_available(), reason="on CPU the test above already runs in float32")
def test_batched_matches_unbatched_float32_gpu():
    """The strict 1e-4 check on GPU, in float32. 1.5B only: 3B in float32 doesn't fit next to the fp16 model."""
    model, tok, label_ids = load_model(MODELS[0], "cuda", torch.float32, INSTRUCTION, SHORT_REVIEW)
    try:
        check_batched_vs_unbatched(model, tok, label_ids)
    finally:
        del model
        torch.cuda.empty_cache()


@pytest.mark.slow
def test_deterministic(loaded):
    """The same batch scored twice gives exactly the same values."""
    model, tok, label_ids = loaded
    reviews = [SHORT_REVIEW, LONG_REVIEW]
    first = score_np(model, tok, label_ids, reviews)
    second = score_np(model, tok, label_ids, reviews)
    assert np.array_equal(first[0], second[0])
    assert np.array_equal(first[1], second[1])


@pytest.mark.slow
def test_order_invariance(loaded):
    """Reversing the batch reverses the outputs (catches padding / indexing mix-ups)."""
    model, tok, label_ids = loaded
    reviews = [SHORT_REVIEW, LONG_REVIEW, OBVIOUS[0][0]]
    fwd_pos, fwd_neg = score_np(model, tok, label_ids, reviews)
    rev_pos, rev_neg = score_np(model, tok, label_ids, reviews[::-1])
    np.testing.assert_allclose(fwd_pos, rev_pos[::-1], atol=1e-4)
    np.testing.assert_allclose(fwd_neg, rev_neg[::-1], atol=1e-4)


@pytest.mark.slow
def test_obvious_sentences(loaded):
    """Hand-written obvious reviews (both labels) get the expected label, via score_batch -> predict."""
    model, tok, label_ids = loaded
    reviews = [r for r, _ in OBVIOUS]
    gold = [g for _, g in OBVIOUS]
    prompts = [make_prompt(tok, r) for r in reviews]
    logp_pos, logp_neg = score_batch(model, tok, prompts, label_ids)
    preds = [int(p) for p in predict(as_numpy(logp_pos), as_numpy(logp_neg))]
    assert preds == gold


@pytest.mark.slow
def test_label_mass(loaded):
    """The two label tokens hold most of the probability of the first answer token.

    If this fails, the model's first answer token is usually something else ("Positive", "The", ...),
    so the comparison happens in the tail of the distribution. Fix the instruction, not the threshold.
    The 0.5 threshold is a placeholder to confirm by looking at the printed values.
    """
    model, tok, label_ids = loaded
    reviews = [r for r, _ in OBVIOUS]
    logp_pos, logp_neg = score_np(model, tok, label_ids, reviews)
    mass = np.exp(logp_pos) + np.exp(logp_neg)
    print(f"\nlabel mass per review: {np.round(mass, 3).tolist()}")
    assert (mass > 0.5).all()
