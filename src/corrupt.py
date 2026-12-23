import random
import math
from src.tagging import PROTECTED, normalize, tokenize, eligible_indices

# Keyboard neighbours of each letter on a QWERTY keyboard
KEYBOARD_NEIGHBOURS = {
    "q": "wa",
    "w": "qeas",
    "e": "wrsd",
    "r": "etdf",
    "t": "ryfg",
    "y": "tugh",
    "u": "yihj",
    "i": "uojk",
    "o": "ipkl",
    "p": "ol",
    "a": "qwsz",
    "s": "weadzx",
    "d": "ersfxc",
    "f": "rtdgcv",
    "g": "tyfhvb",
    "h": "yugjbn",
    "j": "uihknm",
    "k": "iojlm",
    "l": "opk",
    "z": "asx",
    "x": "sdzc",
    "c": "dfxv",
    "v": "fgcb",
    "b": "ghvn",
    "n": "hjbm",
    "m": "jkn",
}


def swap_letters(word: str, rng: random.Random) -> str:
    """Swap two consecutive letters in the word."""

    positions = [i for i in range(len(word) - 1) if word[i].isalpha() and word[i + 1].isalpha()]

    if not positions:
        raise ValueError(f"Swap error: no two consecutive letters to swap in {word!r}")

    swap_index = rng.choice(positions)

    return word[:swap_index] + word[swap_index + 1] + word[swap_index] + word[(swap_index + 2) :]


def delete_letter(word: str, rng: random.Random) -> str:
    """Delete a random letter in the word."""

    positions = [i for i, c in enumerate(word) if c.isalpha()]

    if not positions:
        raise ValueError(f"no letter to delete in {word!r}")

    delete_index = rng.choice(positions)
    return word[:delete_index] + word[(delete_index + 1) :]


def insert_letter(word: str, rng: random.Random) -> str:
    """Insert a random neighbour letter in the word."""

    positions = [i for i, c in enumerate(word) if c.lower() in KEYBOARD_NEIGHBOURS]

    if not positions:
        raise ValueError(f"no letter to insert next to in {word!r}")

    insert_index = rng.choice(positions)

    letter = word[insert_index]
    neighbour = rng.choice(KEYBOARD_NEIGHBOURS[letter.lower()])
    if letter.isupper():
        neighbour = neighbour.upper()

    return word[:insert_index] + neighbour + word[(insert_index):]


def replace_letter(word: str, rng: random.Random) -> str:
    """Replace a random letter with a neighbouring letter in the word."""

    positions = [i for i, c in enumerate(word) if c.lower() in KEYBOARD_NEIGHBOURS]

    if not positions:
        raise ValueError(f"no letter to replace in {word!r}")

    replace_index = rng.choice(positions)

    letter = word[replace_index]
    neighbour = rng.choice(KEYBOARD_NEIGHBOURS[letter.lower()])
    if letter.isupper():
        neighbour = neighbour.upper()

    return word[:replace_index] + neighbour + word[(replace_index + 1) :]


def make_typo(word: str, rng: random.Random) -> str:
    """Apply a random typo error to the word."""

    typos = [swap_letters, delete_letter, insert_letter, replace_letter]

    while True:
        operation = rng.choice(typos)
        typo_word = operation(word, rng)
        fail = typo_word == word or normalize(typo_word) in PROTECTED
        if not fail:
            return typo_word


def count_to_corrupt(words: list[str], rate: float | None, k: int | None) -> int:
    """Given either k or rate, return the number of words to corrupt in the sentence."""

    if rate is not None and k is not None:
        raise ValueError("give only one of rate and k, not both")

    if k is not None:
        if k < 1:
            raise ValueError("k must be at least 1")
        return k

    if rate is None:
        raise ValueError("give either rate or k")

    if rate <= 0 or rate > 1:
        raise ValueError("rate out of range (must be 0 < rate <= 1)")

    valid_words = sum(any(c.isalpha() for c in word) for word in words)

    return math.floor(valid_words * rate + 0.5)


def corrupt(
    text: str,
    location: str,
    error_type: str,
    lexicon: set[str],
    rng: random.Random,
    rate: float | None = None,
    k: int | None = None,
) -> tuple[str, list[int]]:
    """Return the corrupted text and the sorted positions of the changed words."""

    if error_type != "typo":
        raise ValueError("error_type must be typo")

    words = tokenize(text)
    candidates = eligible_indices(words, location, lexicon)

    n = count_to_corrupt(words, rate, k)

    if n > len(candidates):
        raise ValueError(f"need {n} words but only {len(candidates)} eligible for {location!r}")

    to_corrupt = sorted(rng.sample(candidates, n))

    for i in to_corrupt:
        words[i] = make_typo(words[i], rng)

    return " ".join(words), to_corrupt
