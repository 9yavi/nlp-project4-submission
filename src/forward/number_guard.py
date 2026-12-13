"""Choose among complete translations using only source and candidate text."""
import re
from collections import Counter

DIGITS = re.compile(r"\d+")
CLOCK = re.compile(r"(?<!\d)([01]?\d|2[0-3]):([0-5]\d)(?!\d)")
DASH_RANGE = re.compile(r"(?<=\d)[–—](?=\d)")
# Normalize superscripts on units only. NFKC on a full sentence can fuse mixed fractions.
POWER = re.compile(r"(?<=[^\W\d_])[²³]")
MARKERS = re.compile(r"[%$€£¥₸°−]")


def digits(text):
    return Counter(DIGITS.findall(text))


def signature(text):
    units = POWER.sub(lambda m: "2" if m[0] == "²" else "3", text)
    return DIGITS.findall(units), Counter(MARKERS.findall(units))


def matches(source, candidate):
    """Keep the digit order, multiplicity, visible markers and explicit clock times."""
    if not candidate.strip() or signature(source) != signature(candidate):
        return False
    times = Counter(CLOCK.findall(source))
    observed = Counter(re.findall(r"(?<!\d)([01]?\d|2[0-3])[:.]([0-5]\d)(?!\d)", candidate))
    return not (times - observed)


def choose(source, direct, normalized, english, pivot):
    """A passing numeric check is never a certification of translation quality."""
    if matches(source, direct):
        return direct, "direct"
    if DIGITS.search(source):
        if matches(source, normalized):
            return normalized, "normalized"
        if matches(source, english) and matches(source, pivot):
            return pivot, "pivot"
    return direct, "review"
