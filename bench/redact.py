"""Mask US Social Security numbers in RVL-CDIP OCR text before it goes to a hosted API.

The user approved sending the public RVL-CDIP subset to hosted models on 2026-12-30. Some of its pages
print real SSNs, which a document-type question doesn't need, so their digits become "#" (the layout
stays the same). Names, addresses and birth dates are not masked. OCR errors can hide a number from
these patterns, so this lowers the exposure; it does not guarantee that none is left.
"""

from __future__ import annotations

import re

_DIGIT = re.compile(r"\d")
# 3-2-4 digits with a separator (hyphen, dash, dot, space), whatever their values
_SHAPED = re.compile(r"(?<!\d)\d{3}\s?[-\u2010-\u2015. ]\s?\d{2}\s?[-\u2010-\u2015. ]\s?\d{4}(?!\d)")
# any digits soon after a mention of a Social Security number
_MENTION = re.compile(r"(?i)(?:social\s+security|\bS\.?\s?S\.?\s?(?:N\b|A\.?\s?N\b|\#|no\b|number\b))[^\d]{0,40}(\d[\d\s.\-\u2010-\u2015]{6,14}\d)")


def mask_ssn(text: str) -> tuple[str, int]:
    """-> (text with SSN digits replaced by '#', number of places masked)."""
    n = 0

    def shaped(m: re.Match) -> str:
        nonlocal n
        n += 1
        return _DIGIT.sub("#", m.group(0))

    def mention(m: re.Match) -> str:
        nonlocal n
        n += 1
        start = m.start(1) - m.start(0)
        return m.group(0)[:start] + _DIGIT.sub("#", m.group(1))

    return _MENTION.sub(mention, _SHAPED.sub(shaped, text)), n
