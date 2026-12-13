"""Local, deterministic math answer extraction and verification.

This replaces the private HTTP extractor/checker used by the original
research environment.  Gold answers are only consumed by ``is_correct``;
``extract_answer`` is safe to use for label-free inference and voting.
"""

from __future__ import annotations

import re
from functools import lru_cache
from typing import Any, List

from math_verify import parse, verify


_BOX_START = re.compile(r"\\boxed\s*\{")
_ANSWER_LINE = re.compile(
    r"(?im)(?:final\s+answer|answer)\s*(?:is|:|=)?\s*(.+?)\s*$"
)


def _last_balanced_box(text: str) -> str | None:
    """Return the contents of the last balanced ``\\boxed{...}``."""
    matches = list(_BOX_START.finditer(text))
    for match in reversed(matches):
        start = match.end()
        depth = 1
        for idx in range(start, len(text)):
            char = text[idx]
            if char == "{":
                depth += 1
            elif char == "}":
                depth -= 1
                if depth == 0:
                    return text[start:idx].strip()
    return None


def extract_answer(text: str) -> str:
    """Extract a final answer without consulting a reference answer."""
    if not text:
        return ""
    boxed = _last_balanced_box(text)
    if boxed:
        return boxed
    answer_lines = _ANSWER_LINE.findall(text[-4096:])
    if answer_lines:
        return answer_lines[-1].strip().strip("$ .")
    nonempty = [line.strip() for line in text.splitlines() if line.strip()]
    return nonempty[-1].strip("$ .") if nonempty else ""


@lru_cache(maxsize=65_536)
def parse_answer(text: str) -> List[Any]:
    """Parse an answer into comparable symbolic/string candidates."""
    if not text:
        return []
    try:
        parsed = parse(text)
    except Exception:
        parsed = []
    if parsed:
        return parsed
    extracted = extract_answer(text)
    if extracted and extracted != text:
        try:
            return parse(extracted)
        except Exception:
            return []
    return []


@lru_cache(maxsize=65_536)
def _normalize_string(text: str) -> str:
    text = extract_answer(text) or text
    text = text.lower().strip().strip("$ .")
    replacements = {
        "\\dfrac": "\\frac",
        "\\tfrac": "\\frac",
        "\\left": "",
        "\\right": "",
        "\\,": "",
        "\\!": "",
        "−": "-",
        "π": "\\pi",
    }
    for old, new in replacements.items():
        text = text.replace(old, new)
    return re.sub(r"\s+", "", text)


@lru_cache(maxsize=65_536)
def equivalent(left: str, right: str) -> bool:
    """Compare two answers without assigning either one a special role."""
    if left and right and _normalize_string(left) == _normalize_string(right):
        return True
    left_parsed = parse_answer(left)
    right_parsed = parse_answer(right)
    if left_parsed and right_parsed:
        try:
            if verify(left_parsed, right_parsed):
                return True
        except Exception:
            pass
    return False


def is_correct(response: str, gold: str) -> bool:
    """Return whether a model response matches a gold answer."""
    return equivalent(response, gold)


def is_local_endpoint(urls: Any) -> bool:
    if urls is None:
        return True
    if isinstance(urls, str):
        return urls.lower() == "local"
    if isinstance(urls, (list, tuple)):
        return not urls or all(str(url).lower() == "local" for url in urls)
    return False
