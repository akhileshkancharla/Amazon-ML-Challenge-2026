"""Exact parsing, normalization, scoring and reproducible configuration."""
from __future__ import annotations

import csv
import hashlib
import json
import re
import unicodedata as ud
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Iterator

SOURCE_HEADER = ("entity_id", "business_name", "business_address", "country")
TRUTH_HEADER = ("source1_entity_id", "matched_entity_ids")
SUFFIX = {"llc", "inc", "incorporated", "corp", "corporation", "ltd", "limited", "private", "pvt", "llp", "pllc", "sarl", "sas", "sasu", "eurl", "sa"}
DEV_CONSONANTS = dict(zip("कखगघङचछजझञटठडढणतथदधनपफबभमयरलवशषसह", "k kh g gh ng ch chh j jh ny t th d dh n t th d dh n p ph b bh m y r l v sh sh s h".split()))
DEV_VOWELS = dict(zip("अआइईउऊऋएऐओऔ", "a a i i u u ri e ai o au".split()))
DEV_SIGNS = dict(zip("ािीुूृेैोौ", "a i i u u ri e ai o au".split()))
TAMIL_CONSONANTS = dict(zip("கஙசஞடணதநபமயரலவழளறனஜஷஸஹ", "k ng ch ny t n th n p m y r l v zh l r n j sh s h".split()))
TAMIL_VOWELS = dict(zip("அஆஇஈஉஊஎஏஐஒஓஔ", "a a i i u u e e ai o o au".split()))
TAMIL_SIGNS = dict(zip("ாிீுூெேைொோௌ", "a i i u u e e ai o o au".split()))


@dataclass(frozen=True)
class Config:
    seed: int = 17
    lockbox_seed: int = 20260925
    lockbox_fraction: float = 0.1
    folds: int = 5
    gallery_fraction: float = 0.05
    query_count: int = 10000
    max_name_k: int = 40
    max_address_k: int = 30
    max_combined_k: int = 30
    max_suffix_k: int = 20
    max_translit_k: int = 30
    max_rare_k: int = 30
    max_numeric_k: int = 20
    max_exact_k: int = 30
    rescue_k: int = 5
    total_cap_per_source: int = 160
    preserve_top: int = 5
    max_query_grams: int = 12
    gram_pairing: bool = False

    @classmethod
    def load(cls, path: str | Path) -> Config:
        obj = json.loads(Path(path).read_text(encoding="utf-8"))
        allowed = {f.name for f in fields(cls)}
        if set(obj) != allowed:
            raise ValueError(f"config keys mismatch: missing={allowed-set(obj)}, extra={set(obj)-allowed}")
        c = cls(**obj)
        if not (0 <= c.lockbox_fraction < 1 and 0 < c.gallery_fraction <= 1 and c.folds >= 2 and c.query_count > 0):
            raise ValueError("invalid split sizes")
        if min(c.max_name_k, c.max_address_k, c.total_cap_per_source, c.preserve_top) < 1 or c.max_query_grams < 2:
            raise ValueError("invalid retrieval limits")
        return c


def sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def stable_int(text: str, seed: int = 0) -> int:
    return int.from_bytes(hashlib.blake2b(f"{seed}|{text}".encode(), digest_size=8).digest(), "big")


def read_tsv(path: str | Path, header: tuple[str, ...]) -> Iterator[tuple[str, ...]]:
    with open(path, "r", encoding="utf-8", newline="") as f:
        reader = csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE, strict=True)
        actual = tuple(next(reader))
        if actual != header:
            raise ValueError(f"{path}: expected {header}, got {actual}")
        for line_no, row in enumerate(reader, 2):
            if len(row) != len(header):
                raise ValueError(f"{path}:{line_no}: expected {len(header)} tab fields, got {len(row)}")
            yield tuple(row)


def read_truth(path: str | Path) -> Iterator[tuple[str, tuple[str, ...]]]:
    for qid, value in read_tsv(path, TRUTH_HEADER):
        ids = tuple(value.split(",")) if value else ()
        if len(ids) != len(set(ids)) or any(not x.startswith(("S2-", "S3-")) for x in ids):
            raise ValueError(f"invalid truth list for {qid}")
        yield qid, ids


def norm(text: str, strip_accents: bool = False) -> str:
    text = ud.normalize("NFKC", text).casefold()
    if strip_accents:
        text = "".join(c for c in ud.normalize("NFD", text) if ud.category(c) != "Mn")
    return " ".join("".join(c if (c.isalnum() or c.isspace()) else " " for c in text).split())


def transliterate(text: str) -> str:
    """Small deterministic Devanagari romanization view; never replaces raw text."""
    s = ud.normalize("NFKC", text)
    out = []
    for i, c in enumerate(s):
        if c in DEV_CONSONANTS:
            nxt = s[i + 1] if i + 1 < len(s) else ""
            out.append(DEV_CONSONANTS[c] + ("" if nxt in DEV_SIGNS or nxt == "्" or not nxt or nxt.isspace() else "a"))
        elif c in DEV_VOWELS:
            out.append(DEV_VOWELS[c])
        elif c in DEV_SIGNS:
            out.append(DEV_SIGNS[c])
        elif c in TAMIL_CONSONANTS:
            nxt = s[i + 1] if i + 1 < len(s) else ""
            out.append(TAMIL_CONSONANTS[c] + ("" if nxt in TAMIL_SIGNS or nxt == "்" or not nxt or nxt.isspace() else "a"))
        elif c in TAMIL_VOWELS:
            out.append(TAMIL_VOWELS[c])
        elif c in TAMIL_SIGNS:
            out.append(TAMIL_SIGNS[c])
        elif c == "ं":
            out.append("n")
        elif c == "ः":
            out.append("h")
        elif c in ("्", "்"):
            pass
        else:
            out.append(c)
    return norm("".join(out), strip_accents=True)


def views(name: str, address: str) -> dict[str, str | tuple[str, ...]]:
    n, a = norm(name), norm(address)
    tokens = n.split()
    suffix = list(tokens)
    while len(suffix) > 1 and suffix[-1] in SUFFIX:
        suffix.pop()
    return {
        "name": n, "address": a, "name_ascii": norm(name, True), "address_ascii": norm(address, True),
        "name_sorted": " ".join(sorted(tokens)), "suffix_name": " ".join(sorted(suffix)),
        "translit_name": transliterate(name), "translit_address": transliterate(address),
        "numbers": tuple(re.findall(r"\d+", n + " " + a)),
        "acronym": "".join(t[0] for t in suffix if t),
    }


def grams(text: str, sizes: tuple[int, ...] = (3, 4, 5)) -> tuple[str, ...]:
    s = "^" + text.replace(" ", "_") + "$"
    return tuple(sorted({"g" + part.encode("utf-8").hex() for n in sizes for part in (s[i:i+n] for i in range(max(0, len(s)-n+1)))}))


def f05(predicted: set[str], true: set[str]) -> float:
    if not true:
        return 1.0 if not predicted else 0.0
    tp = len(predicted & true)
    return 1.25 * tp / (len(predicted) + 0.25 * len(true)) if predicted else 0.0


def detected_script(text: str) -> str:
    if any("DEVANAGARI" in ud.name(c, "") for c in text):
        return "Devanagari"
    if any("TAMIL" in ud.name(c, "") for c in text):
        return "Tamil"
    if any("CYRILLIC" in ud.name(c, "") for c in text):
        return "Cyrillic"
    if any(ord(c) > 127 for c in text):
        return "other_non_ascii"
    return "ASCII"
