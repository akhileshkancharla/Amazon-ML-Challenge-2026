"""Label-free weak-query gating and bounded residual search on the E02 gallery."""
from __future__ import annotations

import sqlite3
import unicodedata as ud
from collections import defaultdict

from rapidfuzz import fuzz

from .core import views
from .fast_blocks import retrieve
from .pair_features import features
from .retrieval import _numeric_block, _search, _terms

CHANNELS = ("larger_limits", "transliteration", "name_ngrams", "address_ngrams",
            "sorted_suffix_name", "rare_numeric", "lexical_fallback")


def weak_reasons(query: tuple[str, str, str], candidates: list[dict], probabilities: list[float],
                 threshold: float = .70) -> list[str]:
    """All predicates use only information present at test inference."""
    name, address, _ = query
    ordered = sorted(probabilities, reverse=True)
    reasons = []
    if not any(p >= threshold for p in probabilities):
        reasons.append("no_selected_matches")
    if not ordered or ordered[0] < .85:
        reasons.append("low_best_probability")
    if len(candidates) < 12:
        reasons.append("small_neighborhood")
    if candidates and ordered:
        top = candidates[probabilities.index(ordered[0])]
        evidence = features(query, top)
        if ordered[0] < .98 and abs(evidence[0] - evidence[1]) > .35:
            reasons.append("name_address_disagreement")
    if any(c.isalpha() and "LATIN" not in ud.name(c, "") for c in name + address):
        reasons.append("non_latin_script")
    if not name.strip() or not address.strip():
        reasons.append("missing_field")
    if len(ordered) >= 2 and ordered[0] < .95 and ordered[0] - ordered[1] < .15:
        reasons.append("low_best_second_margin")
    return reasons


def _fetch(blocks: sqlite3.Connection, ids: list[str], channel: str) -> list[dict]:
    result = []
    for rank, eid in enumerate(dict.fromkeys(ids), 1):
        row = blocks.execute("SELECT entity_id,name,address,country FROM records WHERE entity_id=?", (eid,)).fetchone()
        if row:
            result.append({"entity_id": row[0], "name": row[1], "address": row[2],
                           "country": row[3], "source": int(row[0][1]),
                           "channels": {channel: {"rank": rank, "score": 1.0 / rank}}})
    return result


def channel_candidates(blocks: sqlite3.Connection, lexical: sqlite3.Connection,
                       query: tuple[str, str, str], channel: str) -> list[dict]:
    """Search only a query already marked weak; return target rows in E02's gallery."""
    name, address, country = query
    if channel == "larger_limits":
        return retrieve(blocks, name, address, country, per_key=120, cap_per_source=45)
    v = views(name, address)
    ids = []
    for source in (2, 3):
        if channel == "sorted_suffix_name":
            value = str(v["suffix_name"])
            if value:
                ids += [r[0] for r in lexical.execute(
                    f"SELECT entity_id FROM records{source} WHERE country=? AND suffix_key=? ORDER BY entity_id LIMIT 30",
                    (country, value))]
        elif channel == "rare_numeric":
            address_view = dict(v)
            address_view["numbers"] = views("", address)["numbers"]
            ids += [eid for eid, _ in _numeric_block(lexical, source, address_view, country, 25)]
        else:
            kind = {"transliteration": "translit", "name_ngrams": "name",
                    "address_ngrams": "address", "lexical_fallback": "combined"}[channel]
            if channel == "lexical_fallback":
                terms = _terms(v, "combined", 10)
            else:
                terms = _terms(v, kind, 12)
            ids += [eid for eid, _ in _search(lexical, source, kind, terms, country, 25,
                                               gram_pairing=kind in {"name", "address", "translit"})]
    found = _fetch(blocks, ids, channel)
    # Bound scoring work: lexical rank alone is often dominated by common grams.
    qv = views(name, address)
    def quality(item: dict) -> float:
        tv = views(item["name"], item["address"])
        n = max(fuzz.ratio(str(qv["name"]), str(tv["name"])),
                fuzz.ratio(str(qv["translit_name"]), str(tv["translit_name"])),
                fuzz.token_set_ratio(str(qv["suffix_name"]), str(tv["suffix_name"])))
        a = max(fuzz.ratio(str(qv["address"]), str(tv["address"])),
                fuzz.ratio(str(qv["translit_address"]), str(tv["translit_address"])))
        numeric = bool(set(qv["numbers"]) & set(tv["numbers"]))
        return .55 * n + .45 * a + (8 if numeric else 0)
    grouped: dict[int, list[dict]] = defaultdict(list)
    for item in found:
        grouped[item["source"]].append(item)
    return [item for source in (2, 3) for item in sorted(
        grouped[source], key=lambda x: (-quality(x), x["entity_id"]))[:12]]


RESIDUAL_FEATURE_NAMES = ("residual_larger_limits", "residual_transliteration", "residual_name_ngrams",
                          "residual_address_ngrams", "residual_sorted_suffix_name", "residual_rare_numeric",
                          "residual_lexical_fallback", "transliterated_name_ratio", "transliterated_address_ratio")


def residual_features(query: tuple[str, str, str], item: dict) -> list[float]:
    out = features(query, item)
    channels = item["channels"]
    out.extend(float(channel in channels) for channel in CHANNELS)
    qv, tv = views(query[0], query[1]), views(item["name"], item["address"])
    out.append(fuzz.ratio(str(qv["translit_name"]), str(tv["translit_name"])) / 100)
    out.append(fuzz.ratio(str(qv["translit_address"]), str(tv["translit_address"])) / 100)
    return out


def union(base: list[dict], additions: list[dict]) -> list[dict]:
    by_id = {x["entity_id"]: x for x in base}
    for item in additions:
        if item["entity_id"] not in by_id:
            by_id[item["entity_id"]] = item
    return sorted(by_id.values(), key=lambda x: x["entity_id"])
