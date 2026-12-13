"""PII detection and redaction: emails, phone numbers, personal names.

Regexes for emails and phones (US/NANP formats incl. +1, parentheses, dots, dashes, spaces);
a first-name gazetteer followed by a capitalised surname for names. Deliberately precise
rather than exhaustive: every hit is counted and (optionally) redacted, and the gazetteer
excludes first names that double as months or common words (May, June, Will, Mark...).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

EMAIL = re.compile(r"(?<![\w.+-])[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}")
PHONE = re.compile(r"(?<![\w+])(?:\+?1[\s.-]?)?(?:\(\d{3}\)|\d{3})[\s.-]?\d{3}[\s.-]?\d{4}(?!\d)")
FIRST_NAMES = [
    "Aaron",
    "Adam",
    "Aisha",
    "Alex",
    "Alice",
    "Amanda",
    "Amy",
    "Ana",
    "Andrea",
    "Andrew",
    "Angela",
    "Anna",
    "Anthony",
    "Ashley",
    "Barbara",
    "Ben",
    "Benjamin",
    "Brandon",
    "Brian",
    "Carlos",
    "Carol",
    "Catherine",
    "Charles",
    "Chris",
    "Christina",
    "Christopher",
    "Daniel",
    "David",
    "Deborah",
    "Diana",
    "Diego",
    "Donna",
    "Elena",
    "Elizabeth",
    "Emily",
    "Emma",
    "Eric",
    "Fatima",
    "Gabriel",
    "George",
    "Hannah",
    "Helen",
    "Ian",
    "Isabella",
    "James",
    "Jason",
    "Jennifer",
    "Jessica",
    "John",
    "Jonathan",
    "Jose",
    "Joseph",
    "Joshua",
    "Juan",
    "Julia",
    "Karen",
    "Kevin",
    "Kimberly",
    "Laura",
    "Linda",
    "Lisa",
    "Lucas",
    "Luis",
    "Maria",
    "Mary",
    "Matthew",
    "Megan",
    "Michael",
    "Michelle",
    "Mohammed",
    "Nancy",
    "Nicole",
    "Noah",
    "Olivia",
    "Omar",
    "Patricia",
    "Paul",
    "Priya",
    "Rachel",
    "Rebecca",
    "Richard",
    "Robert",
    "Ryan",
    "Sandra",
    "Sarah",
    "Sophia",
    "Stephanie",
    "Steven",
    "Susan",
    "Thomas",
    "Timothy",
    "Victoria",
    "Wei",
    "William",
    "Yuki",
    "Zoe",
]
NAME = re.compile(r"\b(?:" + "|".join(FIRST_NAMES) + r")\s+[A-Z][a-z]+(?:-[A-Z][a-z]+)?\b")
REDACTIONS = (("emails", EMAIL, "[EMAIL]"), ("phones", PHONE, "[PHONE]"), ("names", NAME, "[NAME]"))


@dataclass
class PIIResult:
    text: str
    counts: dict[str, int] = field(default_factory=dict)

    @property
    def found(self) -> bool:
        return any(self.counts.values())


def scan(text: str, redact: bool = True) -> PIIResult:
    """Count PII occurrences; with ``redact`` replace each with a placeholder.

    Patterns run in order on progressively redacted text, so the digits inside an email
    address are never also counted as a phone number.
    """
    counts = {}
    work = text
    for kind, pattern, token in REDACTIONS:
        counts[kind] = len(pattern.findall(work))
        work = pattern.sub(token, work)
    return PIIResult(work if redact else text, counts)
