"""Shared query and evidence normalization for retrieval and answer selection."""
import re

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

_ROMAN = dict(zip(("i", "ii", "iii", "iv", "v", "vi", "vii", "viii", "ix", "x"), range(1, 11)))
_ORDINAL = dict(zip(("first", "second", "third", "fourth", "fifth", "sixth", "seventh",
                    "eighth", "ninth", "tenth"), range(1, 11)))
_SEMESTER = re.compile(
    r"\bsemester\s+(\d{1,2}(?:st|nd|rd|th)?|viii|vii|iii|vi|iv|ix|ii|i|v|x)\b"
    r"|\b(\d{1,2}(?:st|nd|rd|th)?|viii|vii|iii|vi|iv|ix|ii|i|v|x|first|second|third|fourth|"
    r"fifth|sixth|seventh|eighth|ninth|tenth)\s+semester\b"
)
_GENERIC = {"student", "students", "course", "courses", "offered", "college", "institute",
            "need", "list", "tell", "know", "want"}
_FORMS = {
    "examination": "exam", "examinations": "exam", "exams": "exam",
    "registration": "register", "registering": "register", "registered": "register",
    "allows": "allow", "allowed": "allow", "permitted": "allow",
    "paid": "pay", "payment": "pay", "processing": "process",
    "requirements": "require", "required": "require", "requirement": "require",
    "credits": "credit", "maximum": "max", "highest": "max",
    "minimum": "min", "lowest": "min", "weeks": "week",
    "calculated": "calculate", "calculating": "calculate",
    "backlogs": "backlog",
}


def normalize(text: str) -> str:
    text = text.casefold()

    def semester(match: re.Match) -> str:
        value = match[1] or match[2]
        number = _ROMAN.get(value) or _ORDINAL.get(value) or re.sub(r"\D", "", value)
        return f"semester{number}"

    return _SEMESTER.sub(semester, text)


def terms(text: str) -> list[str]:
    words = re.findall(r"\b[\w]+\b", normalize(text))
    return [
        _FORMS.get(word, word)
        for word in words
        if (len(word) > 1 or word.isdecimal()) and word not in ENGLISH_STOP_WORDS
        and word not in _GENERIC
    ]


def trigrams(text: str) -> set[tuple[str, str, str]]:
    words = re.findall(r"\w+", normalize(text))
    return set(zip(words, words[1:], words[2:]))


def course_list_kinds(question: str) -> set[str]:
    if not re.search(r"\b(?:what|which|list|show|tell|offered|available)\b", question, re.I):
        return set()
    if re.search(r"\b(?:register\w*|credit\w*|prerequisite\w*|fail\w*|drop\w*)\b", question, re.I):
        return set()
    if re.search(r"\belectives?\b", question, re.I):
        kinds = {kind for kind in ("professional", "open") if re.search(rf"\b{kind}\b", question, re.I)}
        return kinds or {"professional", "open"}
    if re.search(r"\b(?:courses?|subjects?)\b", question, re.I):
        return {"courses"}
    return set()
