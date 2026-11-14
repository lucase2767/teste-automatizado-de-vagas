"""Small text utilities: normalisation, tokenisation, language detection, sentence spans."""

from __future__ import annotations

import re
import unicodedata

Span = tuple[int, int]

# Keeps tech tokens such as "c++", "c#", "node.js" and "scikit-learn" in one piece.
_TOKEN = re.compile(r"[a-z0-9]+(?:[.+#\-][a-z0-9+#]+)*[+#]*")
_SENTENCE_BREAK = re.compile(r"(?<=[.!?;])\s+")
_LINE = re.compile(r"[^\n]+")

_PT_STOP = frozenset(
    "a o as os um uma de do da dos das em no na nos nas por para com sem e ou que se ao aos "
    "como mais mas não nao ser ter é sao são foi seu sua seus suas este esta esse essa isso "
    "entre sobre até ate também tambem já ja pelo pela à às".split()
)
_EN_STOP = frozenset(
    "a an the of in on at for to with without and or that is are was were be been as by from "
    "this these those it its their our your you we will can more but not have has had "
    "into over under about plus".split()
)
STOPWORDS = _PT_STOP | _EN_STOP


def normalize(text: str) -> str:
    """Lowercase and strip accents, so "Experiência" and "experiencia" match."""
    decomposed = unicodedata.normalize("NFKD", text.lower())
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def tokenize(text: str, *, drop_stopwords: bool = True) -> list[str]:
    tokens = _TOKEN.findall(normalize(text))
    if drop_stopwords:
        tokens = [t for t in tokens if t not in _NORMALIZED_STOP]
    return tokens


_NORMALIZED_STOP = frozenset(normalize(w) for w in STOPWORDS)
_PT_NORM = frozenset(normalize(w) for w in _PT_STOP)
_EN_NORM = frozenset(normalize(w) for w in _EN_STOP)


def detect_language(text: str) -> str:
    """Return "pt" or "en" from stopword counts. Enough for a two-language product."""
    tokens = tokenize(text, drop_stopwords=False)
    pt = sum(t in _PT_NORM for t in tokens)
    en = sum(t in _EN_NORM for t in tokens)
    pt += sum(text.count(ch) for ch in "ãõçáéíóúâêô")
    return "pt" if pt > en else "en"


def line_spans(text: str) -> list[Span]:
    return [m.span() for m in _LINE.finditer(text) if m.group().strip()]


def sentence_spans(text: str) -> list[Span]:
    """Spans of sentences, splitting on line breaks and on end punctuation followed by space."""
    spans: list[Span] = []
    for line_start, line_end in line_spans(text):
        cursor = line_start
        for sep in _SENTENCE_BREAK.finditer(text, line_start, line_end):
            spans.append((cursor, sep.start()))
            cursor = sep.end()
        if cursor < line_end:
            spans.append((cursor, line_end))
    return [trim_span(text, s, e) for s, e in spans if text[s:e].strip()]


def trim_span(text: str, start: int, end: int) -> Span:
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    return start, end


def squash(text: str) -> str:
    """Collapse whitespace and case, for tolerant verbatim comparisons."""
    return " ".join(text.split()).casefold()


# Words that open almost every job requirement and say nothing about its content.
BOILERPLATE = frozenset(
    "experiencia conhecimento conhecimentos familiaridade vivencia dominio capacidade "
    "habilidade habilidades boa bom solido solida solidos solidas desejavel nivel usando uso "
    "experience knowledge familiarity skills skill ability strong solid good working proven "
    "understanding level using hands-on plus".split()
)


def clean_query(requirement: str) -> str:
    """Drop requirement boilerplate, keeping the original surface form of what remains.

    "Experiência com bancos de dados vetoriais" -> "bancos de dados vetoriais". A generic
    opener makes every query look like every "experience" line of a CV.
    """
    words = [w for w in requirement.split() if normalize(w.strip(".,;:()")) not in BOILERPLATE]
    while words and normalize(words[0].strip(".,;:()")) in _NORMALIZED_STOP:
        words.pop(0)
    while words and normalize(words[-1].strip(".,;:()")) in _NORMALIZED_STOP:
        words.pop()
    return " ".join(words) or requirement
