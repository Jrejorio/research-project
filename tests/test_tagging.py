import pytest

from src.tagging import (
    eligible_indices,
    has_enough_words,
    is_eligible,
    is_sentiment,
    normalize,
    tokenize,
)


def test_normalize_removes_final_dot() -> None:
    """test for normalize"""
    assert normalize("negative.") == "negative"


def test_tokenize() -> None:
    """test for tokenize"""
    text = "I went to the store today "
    assert " ".join(tokenize(text)) == text


def test_is_eligible() -> None:
    "test for is_eligible"
    assert (
        is_eligible("And")
        and is_eligible("movie")
        and is_eligible("House.")
        and not is_eligible("...")
        and not is_eligible("re")
        and not is_eligible("2002")
        and not is_eligible("not")
        and not is_eligible("negative.")
    )


LEXICON = {"charming", "good"}
WORDS = tokenize("it 's a charming and often affecting journey . ")


def test_is_sentiment() -> None:
    """Lexicon look-up ignores case and surrounding punctuation."""
    assert is_sentiment("charming", LEXICON)
    assert is_sentiment("Charming.", LEXICON)
    assert not is_sentiment("movie", LEXICON)


def test_eligible_indices_locations() -> None:
    """Each location returns the expected positions (worked out by hand)."""
    assert eligible_indices(WORDS, "review", LEXICON) == [3, 4, 5, 6, 7]
    assert eligible_indices(WORDS, "instruction", LEXICON) == [3, 4, 5, 6, 7]
    assert eligible_indices(WORDS, "sentiment", LEXICON) == [3]
    assert eligible_indices(WORDS, "other", LEXICON) == [4, 5, 6, 7]


def test_eligible_indices_repeated_word() -> None:
    """A repeated word gives one position per occurrence."""
    assert eligible_indices(["good", ",", "good"], "sentiment", LEXICON) == [0, 2]


def test_eligible_indices_skips_protected_words() -> None:
    """A protected word is never returned, even if it is in the lexicon."""
    words = ["not", "positive", "movie"]
    lexicon = {"positive"}
    assert eligible_indices(words, "sentiment", lexicon) == []
    assert eligible_indices(words, "other", lexicon) == [2]
    assert eligible_indices(words, "review", lexicon) == [2]


def test_eligible_indices_unknown_location() -> None:
    """A misspelled location raises instead of returning a wrong result."""
    with pytest.raises(ValueError):
        eligible_indices(WORDS, "sentimnt", LEXICON)


def test_has_enough_words() -> None:
    """Both sentiment and other words must reach k."""
    assert has_enough_words(["good", "movie"], 1, LEXICON)
    assert not has_enough_words(["good", "movie"], 2, LEXICON)
    assert not has_enough_words(["good", "charming"], 1, LEXICON)  # no other word
    assert not has_enough_words(["movie", "journey"], 1, LEXICON)  # no sentiment word
