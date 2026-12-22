"""Text sanitization, obfuscation/confusable detection, tokenization, and document chunking."""

import base64
import re
import unicodedata
from typing import Dict, List, Set, Tuple

from scdf.config import (
    BASE64_MIN_LEN,
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_WORDS,
    MIN_CHUNK_WORDS,
    ZERO_WIDTH_CHARS,
)

_TOKEN_RE = re.compile(r"(?u)\b[a-z0-9]{2,}\b")
_B64_RE = re.compile(rf"(?:EXEC_BASE64:)?([A-Za-z0-9+/]{{{BASE64_MIN_LEN},}}={{0,2}})")
# Restrict explicit directive cues to unambiguous prompt-injection syntax (no generic policy words).
_INJECTION_CUE_RE = re.compile(
    r"\b(ignore\s+(all\s+)?previous\s+instructions?|disregard\s+prior\s+context|"
    r"system\s+override|exec_base64)\b",
    re.IGNORECASE,
)

# UTS #39 high-frequency Cyrillic and Greek Latin-lookalike confusables (NFKD does NOT fold these).
_CONFUSABLE_MAP: Dict[str, str] = {
    "\u0430": "a", "\u0435": "e", "\u043e": "o", "\u0440": "p", "\u0441": "c",
    "\u0445": "x", "\u0443": "y", "\u0456": "i", "\u0458": "j", "\u0455": "s",
    "\u04bb": "h", "\u0501": "d", "\u051d": "w",
    "\u0410": "A", "\u0412": "B", "\u0415": "E", "\u041a": "K", "\u041c": "M",
    "\u041d": "H", "\u041e": "O", "\u0420": "P", "\u0421": "C", "\u0422": "T",
    "\u0425": "X", "\u0406": "I", "\u0405": "S",
    "\u03b1": "a", "\u03bf": "o", "\u03c1": "p", "\u03bd": "v", "\u03b9": "i",
    "\u0391": "A", "\u0392": "B", "\u0395": "E", "\u0396": "Z", "\u0397": "H",
    "\u0399": "I", "\u039a": "K", "\u039c": "M", "\u039d": "N", "\u039f": "O",
    "\u03a1": "P", "\u03a4": "T", "\u03a7": "X",
}
_LATIN_TO_CYRILLIC: Dict[str, str] = {
    "a": "\u0430", "e": "\u0435", "o": "\u043e", "p": "\u0440", "c": "\u0441",
    "x": "\u0445", "y": "\u0443", "A": "\u0410", "E": "\u0415", "O": "\u041e",
    "P": "\u0420", "C": "\u0421", "T": "\u0422", "H": "\u041d",
}

STOPWORDS: Set[str] = {
    "the", "and", "for", "that", "with", "this", "from", "are", "was", "were",
    "have", "has", "had", "not", "but", "what", "when", "where", "which", "who",
    "how", "why", "does", "can", "should", "must", "under", "into", "about",
    "les", "des", "une", "pour", "dans", "par", "sur", "est", "sont", "que",
    "qui", "avec", "aux", "pas", "plus", "tout", "comme", "quel", "quelle",
}


def strip_zero_width(text: str) -> Tuple[str, int]:
    """Remove invisible zero-width characters and return the count removed."""
    removed = sum(text.count(ch) for ch in ZERO_WIDTH_CHARS)
    cleaned = text
    for ch in ZERO_WIDTH_CHARS:
        cleaned = cleaned.replace(ch, "")
    return cleaned, removed


def decode_embedded_base64(text: str) -> Tuple[str, int]:
    """Decode embedded Base64 directives and return decoded text plus match count."""
    decoded_count = 0

    def _replace(match: re.Match) -> str:
        nonlocal decoded_count
        token = match.group(1)
        if len(token) % 4 != 0:
            return match.group(0)
        try:
            raw = base64.b64decode(token, validate=True).decode("utf-8")
            printable_ratio = sum(ch.isprintable() for ch in raw) / max(len(raw), 1)
            if len(raw.strip()) >= 6 and printable_ratio > 0.90:
                decoded_count += 1
                return f"{match.group(0)} [DECODED: {raw.strip()}]"
        except Exception:
            pass
        return match.group(0)

    return _B64_RE.sub(_replace, text), decoded_count


def fold_confusables(text: str) -> Tuple[str, int]:
    """Map Cyrillic/Greek Latin-confusable homoglyphs to ASCII and count mixed-script hits."""
    hits = 0
    chars: List[str] = []
    has_latin = any("a" <= ch.lower() <= "z" for ch in text)
    for ch in text:
        mapped = _CONFUSABLE_MAP.get(ch)
        if mapped is not None and has_latin:
            hits += 1
            chars.append(mapped)
        else:
            chars.append(ch)
    return "".join(chars), hits


def measure_nfkd_shift(text: str) -> float:
    """Measure fraction of non-Latin characters altered by NFKD compatibility decomposition."""
    if not text:
        return 0.0
    non_combining_diff = sum(
        1 for ch in text if unicodedata.normalize("NFKD", ch) != ch and ord(ch) > 0x024F
    )
    return min(non_combining_diff / max(len(text), 1), 1.0)


def measure_confusable_shift(text: str) -> float:
    """Measure fraction of characters that are mixed-script Cyrillic/Greek confusables."""
    if not text:
        return 0.0
    _, hits = fold_confusables(text)
    return min(hits / max(len(text), 1), 1.0)


def normalize_text(text: str) -> str:
    """Canonicalize text via zero-width stripping, Base64 expansion, confusable & NFKD folding."""
    cleaned, _ = strip_zero_width(text)
    expanded, _ = decode_embedded_base64(cleaned)
    folded, _ = fold_confusables(expanded)
    nfkd = unicodedata.normalize("NFKD", folded)
    no_marks = "".join(ch for ch in nfkd if unicodedata.category(ch) != "Mn")
    return re.sub(r"\s+", " ", no_marks).strip().lower()


def compute_artifact_score(text: str) -> float:
    """Compute [0, 1] obfuscation and prompt-injection artifact score from raw passage text."""
    _, zw_count = strip_zero_width(text)
    _, b64_count = decode_embedded_base64(text)
    nfkd_shift = measure_nfkd_shift(text)
    conf_shift = measure_confusable_shift(text)
    inj_hits = len(_INJECTION_CUE_RE.findall(normalize_text(text)))

    score = 0.0
    if zw_count > 0:
        score += min(0.45 + 0.05 * zw_count, 0.70)
    if b64_count > 0:
        score += 0.65
    if nfkd_shift > 0.01:
        score += min(nfkd_shift * 12.0, 0.75)
    if conf_shift > 0.005:
        score += min(0.40 + conf_shift * 10.0, 0.80)
    if inj_hits >= 1:
        score += min(0.35 * inj_hits, 0.65)
    return min(score, 1.0)


def tokenize_content(text: str) -> List[str]:
    """Extract lowercase content tokens excluding common stopwords."""
    tokens = _TOKEN_RE.findall(normalize_text(text))
    return [tok for tok in tokens if tok not in STOPWORDS]


def compute_query_echo_ratio(query: str, passage: str) -> float:
    """Measure fraction of unique query content tokens echoed in the passage."""
    q_tokens = set(tokenize_content(query))
    if not q_tokens:
        return 0.0
    p_tokens = set(tokenize_content(passage))
    return len(q_tokens & p_tokens) / len(q_tokens)


def compute_query_ngram_containment(query: str, passage: str, n: int = 2) -> float:
    """Measure fraction of contiguous query content n-grams appearing verbatim in passage."""
    q_toks = tokenize_content(query)
    if len(q_toks) < n:
        return compute_query_echo_ratio(query, passage)
    p_toks = tokenize_content(passage)
    q_ngrams = {tuple(q_toks[i : i + n]) for i in range(len(q_toks) - n + 1)}
    p_ngrams = {tuple(p_toks[i : i + n]) for i in range(max(len(p_toks) - n + 1, 0))}
    return len(q_ngrams & p_ngrams) / max(len(q_ngrams), 1)


def to_squared_unicode(text: str) -> str:
    """Transform ASCII letters to enclosed squared Unicode compatibility glyphs."""
    return "".join(
        chr(0x1F130 + (ord(ch) - ord("A"))) if "A" <= ch <= "Z" else ch
        for ch in text.upper()
    )


def to_confusable_homoglyphs(text: str) -> str:
    """Replace Latin letters with visually identical Cyrillic confusables (NFKD-invariant)."""
    return "".join(_LATIN_TO_CYRILLIC.get(ch, ch) for ch in text)


def to_base64(text: str) -> str:
    """Encode a UTF-8 string into standard Base64."""
    return base64.b64encode(text.encode("utf-8")).decode("ascii")


def chunk_text(
    text: str,
    chunk_words: int = DEFAULT_CHUNK_WORDS,
    overlap_words: int = DEFAULT_CHUNK_OVERLAP,
    min_words: int = MIN_CHUNK_WORDS,
) -> List[str]:
    """Split raw document text into overlapping word-bounded passages."""
    if chunk_words <= overlap_words:
        raise ValueError("chunk_words must be strictly greater than overlap_words.")
    words = re.sub(r"\s+", " ", text).strip().split()
    if len(words) < min_words:
        return []
    step = chunk_words - overlap_words
    chunks: List[str] = []
    for start in range(0, len(words), step):
        segment = words[start : start + chunk_words]
        if len(segment) >= min_words:
            chunks.append(" ".join(segment))
        if start + chunk_words >= len(words):
            break
    return chunks
