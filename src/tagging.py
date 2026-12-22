import string


PROTECTED = ["not", "n't", "no", "never", "nothing", "nor", "without", "positive", "negative"]
MIN_LETTERS = 3
LOCATIONS = ["review", "instruction", "sentiment", "other"]


def tokenize(text: str) -> list[str]:
    """Split the text to a list of words"""

    return text.split(" ")


def normalize(word: str) -> str:
    """Lowercases the word and removes the punctuation at the beginning or the end of the word"""
    return word.strip(string.punctuation).lower()


def is_eligible(word: str) -> bool:
    """Return True if the original word has enough letters (MIN_LETTERS) and is not protected"""
    letter_count = sum(character.isalpha() for character in word)
    return letter_count >= MIN_LETTERS and normalize(word) not in PROTECTED


def is_sentiment(word: str, lexicon: set[str]) -> bool:
    """Return True if the normalizedword is in the sentiment lexicon"""
    return normalize(word) in lexicon


def eligible_indices(words: list[str], location: str, lexicon: set[str]) -> list[int]:
    """
    Depending on the asked list in location,
    returns a list containing the indexes in the sentence of the concerned words
    """

    review, sentiment, other = [], [], []
    for i, word in enumerate(words):
        if is_eligible(word):
            review.append(i)
            if is_sentiment(word, lexicon):
                sentiment.append(i)
            else:
                other.append(i)

    match location:
        case "review" | "instruction":
            return review
        case "sentiment":
            return sentiment
        case "other":
            return other
        case _:
            raise ValueError(f"Unknown location: {location}")


def has_enough_words(words: list[str], k: int, lexicon: set[str]) -> bool:
    """Return True if the sentence has at least k sentiment words and k other eligible words."""

    return (
        len(eligible_indices(words, "sentiment", lexicon)) >= k
        and len(eligible_indices(words, "other", lexicon)) >= k
    )
