import random
from collections.abc import Callable

import pytest

from src.corrupt import (
    corrupt,
    count_to_corrupt,
    delete_letter,
    insert_letter,
    make_typo,
    replace_letter,
    swap_letters,
)
from src.tagging import PROTECTED, normalize, tokenize

LEXICON = {"charming", "good"}
SENTENCE = "it 's a charming and often affecting journey . "  # 8 words containing a letter
N_SEEDS = 300

Typo = Callable[[str, random.Random], str]  # the type of the four typo functions


def all_outputs(typo: Typo, word: str) -> set[str]:
    """Return every result seen for this word over many seeds."""
    return {typo(word, random.Random(seed)) for seed in range(N_SEEDS)}


# --- the four typos: every possible result is listed ---


def test_swap_letters() -> None:
    """Only two neighbouring letters are swapped, never a letter with punctuation."""
    assert all_outputs(swap_letters, "movie") == {"omvie", "mvoie", "moive", "movei"}
    assert all_outputs(swap_letters, "it's") == {"ti's"}


def test_delete_letter() -> None:
    """Exactly one letter is removed, never the punctuation."""
    assert all_outputs(delete_letter, "movie") == {"ovie", "mvie", "moie", "move", "movi"}
    assert all_outputs(delete_letter, "it's") == {"t's", "i's", "it'"}


def test_insert_letter() -> None:
    """A neighbouring key is added before the letter, with the same case."""
    assert all_outputs(insert_letter, "a.") == {"qa.", "wa.", "sa.", "za."}
    assert all_outputs(insert_letter, "A.") == {"QA.", "WA.", "SA.", "ZA."}


def test_replace_letter() -> None:
    """A letter becomes a neighbouring key, with the same case."""
    assert all_outputs(replace_letter, "a.") == {"q.", "w.", "s.", "z."}
    assert all_outputs(replace_letter, "A.") == {"Q.", "W.", "S.", "Z."}


def test_accented_letters_have_no_neighbour() -> None:
    """Letters missing from the keyboard map are skipped instead of crashing."""
    assert all_outputs(replace_letter, "pé") == {"oé", "lé"}
    assert all_outputs(insert_letter, "pé") == {"opé", "lpé"}


@pytest.mark.parametrize("typo", [swap_letters, delete_letter, insert_letter, replace_letter])
def test_typo_without_letters_raises(typo: Typo) -> None:
    """A word without letters cannot receive a typo."""
    with pytest.raises(ValueError):
        typo("...", random.Random(0))


# --- make_typo ---


def test_make_typo_always_changes_the_word() -> None:
    """Swapping the two t's of 'pretty' has no effect, so it must be drawn again."""
    assert "pretty" not in all_outputs(make_typo, "pretty")


@pytest.mark.parametrize("word", ["hot", "Hot", "hot,", "ever", "now"])
def test_make_typo_never_creates_a_protected_word(word: str) -> None:
    """For example 'hot' must never become 'not'."""
    assert all(normalize(output) not in PROTECTED for output in all_outputs(make_typo, word))


def test_make_typo_uses_the_four_typos() -> None:
    """Each kind of typo is drawn at least once."""
    outputs = all_outputs(make_typo, "movie")
    for typo in [swap_letters, delete_letter, insert_letter, replace_letter]:
        assert outputs & all_outputs(typo, "movie")


# --- count_to_corrupt ---


@pytest.mark.parametrize(("rate", "expected"), [(0.05, 0), (0.10, 1), (0.20, 2)])
def test_count_from_rate(rate: float, expected: int) -> None:
    """The rate applies to the 8 words containing a letter: 0.4, 0.8 and 1.6 words."""
    assert count_to_corrupt(tokenize(SENTENCE), rate, None) == expected


@pytest.mark.parametrize(("n_words", "expected"), [(10, 1), (30, 2), (50, 3)])
def test_count_rounds_half_up(n_words: int, expected: int) -> None:
    """0.5, 1.5 and 2.5 words are rounded up (Python's round() would give 0, 2 and 2)."""
    assert count_to_corrupt(["word"] * n_words, 0.05, None) == expected


def test_count_from_k() -> None:
    """In count mode, k is returned as is."""
    assert count_to_corrupt(tokenize(SENTENCE), None, 2) == 2


@pytest.mark.parametrize(
    ("rate", "k"), [(None, None), (0.1, 1), (None, 0), (0, None), (-0.1, None), (10, None)]
)
def test_count_invalid_settings_raise(rate: float | None, k: int | None) -> None:
    """Neither or both of rate and k, or a value out of range, is an error."""
    with pytest.raises(ValueError):
        count_to_corrupt(tokenize(SENTENCE), rate, k)


# --- corrupt ---


@pytest.mark.parametrize(
    ("location", "rate", "k", "n_expected", "allowed"),
    [
        ("review", 0.20, None, 2, {3, 4, 5, 6, 7}),
        ("instruction", 0.20, None, 2, {3, 4, 5, 6, 7}),
        ("sentiment", None, 1, 1, {3}),
        ("other", None, 2, 2, {4, 5, 6, 7}),
    ],
)
def test_corrupt_changes_only_the_reported_words(
    location: str, rate: float | None, k: int | None, n_expected: int, allowed: set[int]
) -> None:
    """The changed words are exactly the reported ones: right number, right location."""
    before = tokenize(SENTENCE)
    seen = set()
    for seed in range(N_SEEDS):
        rng = random.Random(seed)
        text, positions = corrupt(SENTENCE, location, "typo", LEXICON, rng, rate=rate, k=k)
        after = tokenize(text)
        assert len(after) == len(before)
        assert [i for i in range(len(before)) if before[i] != after[i]] == positions
        assert len(positions) == n_expected
        seen.update(positions)
    assert seen == allowed  # every allowed word is reached, and no other


def test_corrupt_is_deterministic() -> None:
    """The same seed gives the same result, different seeds give different results."""

    def run(seed: int) -> tuple[str, list[int]]:
        return corrupt(SENTENCE, "review", "typo", LEXICON, random.Random(seed), k=2)

    assert all(run(seed) == run(seed) for seed in range(20))
    assert len({run(seed)[0] for seed in range(20)}) > 1


def test_corrupt_never_touches_protected_words() -> None:
    """In 'not good', only 'good' can change."""
    for seed in range(N_SEEDS):
        text, positions = corrupt("not good", "review", "typo", LEXICON, random.Random(seed), k=1)
        assert text.startswith("not ")
        assert positions == [1]


def test_corrupt_can_change_nothing_at_low_rate() -> None:
    """5 % of 8 words rounds to 0: the text comes back unchanged."""
    result = corrupt(SENTENCE, "review", "typo", LEXICON, random.Random(0), rate=0.05)
    assert result == (SENTENCE, [])


@pytest.mark.parametrize(
    ("location", "error_type", "k"),
    [
        ("sentiment", "typo", 2),  # only one sentiment word in the sentence
        ("review", "grammar", 1),  # not implemented
        ("sentimnt", "typo", 1),  # misspelled location
    ],
)
def test_corrupt_invalid_settings_raise(location: str, error_type: str, k: int) -> None:
    """Impossible or unknown settings raise instead of returning a wrong result."""
    with pytest.raises(ValueError):
        corrupt(SENTENCE, location, error_type, LEXICON, random.Random(0), k=k)