"""Pair features shared by validation and complete-test inference."""
from __future__ import annotations

from functools import lru_cache

from rapidfuzz import fuzz

from .core import views

CHANNELS = ("exact_name", "exact_address", "suffix", "name_token", "number_address", "name_gram")
FEATURE_NAMES = (
    "name_ratio", "address_ratio", "name_token_set", "address_token_set",
    "name_token_jaccard", "address_token_jaccard", "name_gram_jaccard", "address_gram_jaccard",
    "exact_name", "exact_address", "exact_suffix_name", "exact_sorted_name",
    "number_overlap", "number_contradiction", "number_count_gap",
    "missing_query_name", "missing_target_name", "missing_query_address", "missing_target_address",
    "country_equal", "source3", "channel_count", "channel_rrf", "best_rank_reciprocal", "score_sum",
) + tuple(f"rank_{c}" for c in CHANNELS) + tuple(f"score_{c}" for c in CHANNELS)


@lru_cache(maxsize=20000)
def cached_views(name: str, address: str) -> dict:
    return views(name, address)


def jaccard(a: set[str], b: set[str]) -> float:
    return len(a & b) / len(a | b) if a or b else 1.0


def chargrams(value: str) -> set[str]:
    value = "^" + value.replace(" ", "_") + "$"
    return {value[i:i+3] for i in range(max(0, len(value)-2))}


def features(query: tuple[str, str, str], item: dict) -> list[float]:
    qname, qaddress, qcountry = query
    tv = cached_views(item["name"], item["address"])
    qv = cached_views(qname, qaddress)
    n1, n2 = str(qv["name"]), str(tv["name"])
    a1, a2 = str(qv["address"]), str(tv["address"])
    nums1, nums2 = set(qv["numbers"]), set(tv["numbers"])
    channels = item["channels"]
    out = [
        fuzz.ratio(n1, n2) / 100, fuzz.ratio(a1, a2) / 100,
        fuzz.token_set_ratio(n1, n2) / 100, fuzz.token_set_ratio(a1, a2) / 100,
        jaccard(set(n1.split()), set(n2.split())), jaccard(set(a1.split()), set(a2.split())),
        jaccard(chargrams(n1), chargrams(n2)), jaccard(chargrams(a1), chargrams(a2)),
        float(bool(n1) and n1 == n2), float(bool(a1) and a1 == a2),
        float(bool(qv["suffix_name"]) and qv["suffix_name"] == tv["suffix_name"]),
        float(bool(qv["name_sorted"]) and qv["name_sorted"] == tv["name_sorted"]),
        float(bool(nums1 & nums2)), float(bool(nums1 and nums2 and not nums1 & nums2)),
        abs(len(nums1)-len(nums2)),
        float(not n1), float(not n2), float(not a1), float(not a2),
        float(qcountry == item["country"]), float(item["source"] == 3),
        len(channels), sum(1/(10+c["rank"]) for c in channels.values()),
        max((1/c["rank"] for c in channels.values()), default=0),
        sum(c["score"] for c in channels.values()),
    ]
    out.extend(1/channels[c]["rank"] if c in channels else 0 for c in CHANNELS)
    out.extend(channels[c]["score"] if c in channels else 0 for c in CHANNELS)
    return out
