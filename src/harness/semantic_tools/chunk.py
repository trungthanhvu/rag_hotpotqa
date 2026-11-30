"""Split long passages into balanced groups of sentences or table rows."""

import re

MAX_CHUNK_CHARACTERS = 4000
_SENTENCE_ABBREVIATIONS = {
    "a.m.", "approx.", "capt.", "dr.", "e.g.", "fig.", "i.e.", "inc.",
    "jr.", "ltd.", "mr.", "mrs.", "ms.", "no.", "p.m.", "prof.",
    "rev.", "sr.", "st.", "u.k.", "u.s.", "vs.",
}
_TABLE_SEPARATOR = re.compile(
    r"\s*\|?\s*:?-{3,}:?\s*(?:\|\s*:?-{3,}:?\s*)*\|?\s*"
)


def _split_long_paragraph(text: str) -> list[str]:
    """Split long paragraphs into balanced sentence- or table-row-aligned pieces."""
    if len(text) <= MAX_CHUNK_CHARACTERS:
        return [text]

    # Identify whole units first so a split never cuts through a detected unit.
    normalized = " ".join(text.split())
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    is_table = any(_TABLE_SEPARATOR.fullmatch(line) for line in lines)
    units = lines if is_table else _split_sentences(normalized)
    separator = "\n" if is_table else " "

    # Make the minimum groups produced by a left-to-right pass, allowing an
    # individual unit to exceed the limit rather than breaking it.
    groups: list[list[str]] = []
    current: list[str] = []
    current_length = 0
    for unit in units:
        added_length = len(unit) + (len(separator) if current else 0)
        if current and current_length + added_length > MAX_CHUNK_CHARACTERS:
            groups.append(current)
            current = []
            current_length = 0
            added_length = len(unit)
        current.append(unit)
        current_length += added_length
    if current:
        groups.append(current)

    # Shift whole units between neighbors when that makes their sizes closer.
    _balance_adjacent_groups(groups, separator)
    return [separator.join(group) for group in groups]


def _split_sentences(text: str) -> list[str]:
    """Detect sentence ends using punctuation, whitespace, and common abbreviations."""
    sentences: list[str] = []
    start = 0
    index = 0
    closing_marks = "\"'”’)]}"
    while index < len(text):
        if text[index] not in ".!?":
            index += 1
            continue

        # Include closing quotes and brackets in the preceding sentence.
        end = index + 1
        while end < len(text) and text[end] in ".!?":
            end += 1
        while end < len(text) and text[end] in closing_marks:
            end += 1
        if end < len(text) and not text[end].isspace():
            index = end
            continue
        if text[index] == "." and _is_abbreviation(text[start:end]):
            index = end
            continue

        sentence = text[start:end].strip()
        if sentence:
            sentences.append(sentence)
        while end < len(text) and text[end].isspace():
            end += 1
        start = end
        index = end

    remainder = text[start:].strip()
    if remainder:
        sentences.append(remainder)
    return sentences


def _is_abbreviation(sentence_ending: str) -> bool:
    """Avoid treating common abbreviations and initials as sentence endings."""
    if not sentence_ending.endswith("."):
        return False
    token = sentence_ending.split()[-1].lower()
    if token in _SENTENCE_ABBREVIATIONS:
        return True
    return bool(re.fullmatch(r"[A-Z]\.", sentence_ending.split()[-1]))


def _group_length(group: list[str], separator_length: int) -> int:
    return sum(map(len, group)) + separator_length * (len(group) - 1)


def _balance_adjacent_groups(groups: list[list[str]], separator: str) -> None:
    """Move whole units across neighboring boundaries when that improves balance."""
    if len(groups) < 2:
        return

    changed = True
    while changed:
        changed = False
        for left_index in range(len(groups) - 1):
            left = groups[left_index]
            right = groups[left_index + 1]
            left_length = _group_length(left, len(separator))
            right_length = _group_length(right, len(separator))
            if left_length > right_length and len(left) > 1:
                unit = left[-1]
                candidate_left = left[:-1]
                candidate_right = [unit, *right]
            elif right_length > left_length and len(right) > 1:
                unit = right[0]
                candidate_left = [*left, unit]
                candidate_right = right[1:]
            else:
                continue

            new_left_length = _group_length(candidate_left, len(separator))
            new_right_length = _group_length(candidate_right, len(separator))
            if (
                abs(new_left_length - new_right_length) >= abs(left_length - right_length)
                or new_left_length > MAX_CHUNK_CHARACTERS
                or new_right_length > MAX_CHUNK_CHARACTERS
            ):
                continue
            groups[left_index] = candidate_left
            groups[left_index + 1] = candidate_right
            changed = True
