"""Splits, dedup, balance and the lock.

Rows move between splits only as whole groups, so the variants of one item and both rows of a pair stay together.
A test or calibration row's dedup text is fingerprinted twice: an exact hash of its normalised text and a MinHash
signature over character 5-grams. Any training row that matches either way is dropped. Public benchmarks are matched
on every view of a text (content_views) and, past that, on any shared run of NGRAM_WORDS words (NgramIndex). The lock
records file hashes and the eval fingerprints; `assert_disjoint` refuses a training file that overlaps them.
"""

from __future__ import annotations

import hashlib
import json
import zlib
from collections import Counter, defaultdict
from collections.abc import Iterable
from pathlib import Path

import numpy as np

from ..schema import Row, stable_int
from .common import norm_text, rng_for

NUM_PERM, BANDS = 64, 16
ROWS_PER_BAND = NUM_PERM // BANDS
NEAR_DUP = 0.7
MIN_DEDUP_CHARS = 12  # a shorter normalised text ("{}", "yes", a bare label) says nothing about overlap
NGRAM_WORDS = 13
COMMON_ITEMS = 5  # a text or run of words found in this many benchmark items is boilerplate, not overlap
_SEEDS = np.random.RandomState(20261205).randint(0, 1 << 62, size=NUM_PERM, dtype=np.int64).astype(np.uint64)
_MIX = np.uint64(0x9E3779B97F4A7C15)  # odd multiplier of the rolling hashes (arithmetic mod 2**64)
_EMPTY = np.zeros(0, dtype=np.uint64)


def _mix64(x: np.ndarray) -> np.ndarray:
    """splitmix64's finaliser, elementwise: a bijection of 64-bit integers whose output bits all depend on every input bit."""
    x = x ^ (x >> np.uint64(30))
    x = x * np.uint64(0xBF58476D1CE4E5B9)
    x = x ^ (x >> np.uint64(27))
    x = x * np.uint64(0x94D049BB133111EB)
    return x ^ (x >> np.uint64(31))


def _rolling(codes: np.ndarray, width: int) -> np.ndarray:
    """A 64-bit hash of every run of `width` consecutive codes."""
    n = len(codes) - width + 1
    if n <= 0:
        return _EMPTY
    h = np.zeros(n, dtype=np.uint64)
    for k in range(width):
        h = h * _MIX + codes[k:k + n]
    return h


def fingerprint(text: str) -> str:
    return hashlib.sha256(norm_text(text).encode()).hexdigest()[:24]


def is_dedupable(text: str) -> bool:
    return len(norm_text(text)) >= MIN_DEDUP_CHARS


def minhash(text: str) -> np.ndarray:
    """MinHash signature of the character 5-grams of the first 3000 normalised characters."""
    t = norm_text(text)[:3000].ljust(5, "_")
    codes = np.frombuffer(t.encode("utf-32-le"), dtype=np.uint32).astype(np.uint64)
    h = np.unique(_mix64(_rolling(codes, 5)))
    return _mix64(h[:, None] ^ _SEEDS[None, :]).min(axis=0)  # one keyed hash per permutation


def _bands(sig: np.ndarray):
    for b in range(BANDS):
        yield b, sig[b * ROWS_PER_BAND:(b + 1) * ROWS_PER_BAND].tobytes()


class NearDupIndex:
    def __init__(self) -> None:
        self.sigs: list[np.ndarray] = []
        self.labels: list[str] = []
        self.buckets: dict[tuple[int, bytes], list[int]] = defaultdict(list)
        self.exact: dict[str, str] = {}

    def add(self, text: str, label: str = "") -> None:
        if not is_dedupable(text):
            return
        self.exact.setdefault(fingerprint(text), label)
        sig = minhash(text)
        i = len(self.sigs)
        self.sigs.append(sig)
        self.labels.append(label)
        for key in _bands(sig):
            self.buckets[key].append(i)

    def find(self, text: str) -> tuple[str, str] | None:
        """(label of an indexed text that `text` duplicates, "exact" or "near"), or None."""
        if not is_dedupable(text):
            return None
        fp = fingerprint(text)
        if fp in self.exact:
            return self.exact[fp], "exact"
        sig = minhash(text)
        seen = set()
        for key in _bands(sig):
            for j in self.buckets.get(key, ()):
                if j in seen:
                    continue
                seen.add(j)
                if float((self.sigs[j] == sig).mean()) >= NEAR_DUP:
                    return self.labels[j], "near"
        return None

    def hits(self, text: str) -> bool:
        return self.find(text) is not None


def _ngrams(text: str) -> np.ndarray:
    """A 64-bit hash of every run of NGRAM_WORDS normalised words."""
    words = norm_text(text).split()
    if len(words) < NGRAM_WORDS:
        return _EMPTY
    codes = np.fromiter((zlib.crc32(w.encode()) for w in words), dtype=np.uint64, count=len(words))
    return _rolling(codes, NGRAM_WORDS)


class NgramIndex:
    """The NGRAM_WORDS-word runs of a collection of items (each a list of texts), boilerplate runs left out; each run
    keeps the label of the first item that has it."""

    def __init__(self, items: Iterable[list[str]], labels: Iterable[str] | None = None) -> None:
        per_item = [np.unique(np.concatenate([_ngrams(t) for t in texts] or [_EMPTY])) for texts in items]
        self.item_labels = list(labels) if labels is not None else [""] * len(per_item)
        owner = np.concatenate([np.full(g.size, i, dtype=np.int64) for i, g in enumerate(per_item)] or [np.zeros(0, np.int64)])
        grams, first, counts = np.unique(np.concatenate(per_item or [_EMPTY]), return_index=True, return_counts=True)
        keep = counts < COMMON_ITEMS
        self.grams, self.owner = grams[keep], owner[first[keep]]

    def find(self, texts: list[str]) -> str | None:
        """The label of an item sharing a run of words with `texts`, or None."""
        g = np.concatenate([_ngrams(t) for t in texts] or [_EMPTY])
        if not g.size or not self.grams.size:
            return None
        at = np.minimum(np.searchsorted(self.grams, g), self.grams.size - 1)  # self.grams is sorted (np.unique)
        found = np.flatnonzero(self.grams[at] == g)
        return self.item_labels[self.owner[at[found[0]]]] if found.size else None

    def hits(self, texts: list[str]) -> bool:
        return self.find(texts) is not None


def content_views(*values: object) -> list[str]:
    """The texts to compare for overlap in state and question values: each string, inside JSON too (a string that
    parses as a JSON object or array is read as one), and its part after the first line (the payload of an
    instruction such as "Classify this request:\\n<text>")."""
    out: list[str] = []

    def walk(x: object) -> None:
        if isinstance(x, str):
            s = x.strip()
            if s[:1] in ("{", "["):
                try:
                    walk(json.loads(s))
                    return
                except ValueError:
                    pass
            out.append(s)
            rest = s.partition("\n")[2].strip()
            if rest:
                out.append(rest)
        elif isinstance(x, dict):
            for v in x.values():
                walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)

    for v in values:
        walk(v)
    return [t for t in dict.fromkeys(out) if is_dedupable(t)]


def dedup_text(r: Row) -> str:
    return r.meta.get("dedup_text") or r.state


def row_views(r: Row) -> list[str]:
    """Every text of a row a benchmark item could share: its dedup text, and the views of its state and question."""
    return list(dict.fromkeys([dedup_text(r), *content_views(r.state, r.question)]))


def assign(rows: list[Row], test_share: float, calib_share_of_eval: float) -> dict[str, list[Row]]:
    """Group-level split. force_split=test groups are eval; other groups go to eval with probability test_share."""
    by_group: dict[str, list[Row]] = defaultdict(list)
    for r in rows:
        by_group[r.group].append(r)
    out = {"train": [], "calib": [], "test": []}
    for g, rs in by_group.items():
        forced = any(r.meta.get("force_split") == "test" for r in rs)
        h = (stable_int("split", g) % 10_000) / 10_000
        is_eval = forced or h < test_share
        if not is_eval:
            out["train"].extend(rs)
            continue
        rs = [r for r in rs if not r.meta.get("train_only")]
        if not rs:
            continue
        hc = (stable_int("calib", g) % 10_000) / 10_000
        out["calib" if hc < calib_share_of_eval else "test"].extend(rs)
    return out


def drop_train_overlap(splits: dict[str, list[Row]]) -> tuple[list[Row], dict[str, int]]:
    """Train rows that are exact or near duplicates of an eval row, dropped; returns the kept rows and drops per source."""
    idx = NearDupIndex()
    for name in ("test", "calib"):
        for r in splits[name]:
            idx.add(dedup_text(r))
    kept, dropped = [], Counter()
    for r in splits["train"]:
        if idx.hits(dedup_text(r)):
            dropped[r.source] += 1
        else:
            kept.append(r)
    return kept, dict(dropped)


def class_key(r: Row) -> str:
    if r.family == "routing":
        return "escalate" if r.answer == len(r.options) - 1 else "team"
    if r.family == "policy_severity":
        return f"level{r.answer}"
    return f"a{r.answer}"


def balance(rows: list[Row], cap: dict[str, int], seed: int, max_ratio: float = 1.15) -> list[Row]:
    """Per family: no class above max_ratio x the smallest class (routing keeps its natural team/escalate mix), then
    at most cap[family] rows, each class's share of the cap in proportion to its rows, drawn evenly across sources
    within the class (so a source with its own class mix cannot skew the classes)."""
    out = []
    by_fam: dict[str, list[Row]] = defaultdict(list)
    for r in rows:
        by_fam[r.family].append(r)
    for fam, rs in by_fam.items():
        rng = rng_for("balance", fam, seed)
        rng.shuffle(rs)
        groups = [rs]
        if fam not in ("routing", "typed", "typed_public"):  # typed: drawn uniformly already; public: natural labels
            by_cls: dict[str, list[Row]] = defaultdict(list)
            for r in rs:
                by_cls[class_key(r)].append(r)
            lim = int(min(len(v) for v in by_cls.values()) * max_ratio)
            groups = [v[:lim] for v in by_cls.values()]
        n, total = cap.get(fam, len(rs)), sum(len(g) for g in groups)
        for g in groups:
            quota = n if len(groups) == 1 else n * len(g) // total
            by_src: dict[str, list[Row]] = defaultdict(list)
            for r in g:
                by_src[r.source].append(r)
            picked: list[Row] = []
            while len(picked) < quota and any(by_src.values()):
                for src in list(by_src):
                    if by_src[src] and len(picked) < quota:
                        picked.append(by_src[src].pop())
            out.extend(picked)
    return out


def sample_eval(rows: list[Row], cap: dict[str, int], seed: int) -> list[Row]:
    """Whole groups, up to cap rows per family, spread across sources."""
    by_fam: dict[str, dict[str, list[Row]]] = defaultdict(lambda: defaultdict(list))
    for r in rows:
        by_fam[r.family][r.group].append(r)
    out = []
    for fam, groups in by_fam.items():
        rng = rng_for("eval", fam, seed)
        by_src: dict[str, list[list[Row]]] = defaultdict(list)
        for g in sorted(groups):
            by_src[groups[g][0].source].append(groups[g])
        for v in by_src.values():
            rng.shuffle(v)
        n, picked = cap.get(fam, 10 ** 9), []
        while len(picked) < n and any(by_src.values()):
            for src in list(by_src):
                if by_src[src] and len(picked) < n:
                    picked.extend(by_src[src].pop())
        out.extend(picked)
    return out


def file_sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_lock(out_dir: Path, splits: dict[str, list[Row]], extra: dict) -> dict:
    lock = {"files": {}, "eval_fingerprints": sorted({fingerprint(dedup_text(r)) for s in ("test", "calib")
                                                      for r in splits[s] if is_dedupable(dedup_text(r))}), **extra}
    for name in splits:
        p = out_dir / f"{name}.jsonl"
        lock["files"][name] = {"sha256": file_sha(p), "rows": len(splits[name]),
                               "by_family": dict(Counter(r.family for r in splits[name]))}
    (out_dir / "lock.json").write_text(json.dumps(lock, indent=1))
    return lock


def assert_disjoint(train_rows: list[Row], lock_path: Path) -> None:
    """Refuses training rows whose dedup text matches an eval fingerprint of the lock."""
    lock = json.loads(lock_path.read_text())
    fps = set(lock["eval_fingerprints"])
    bad = [r.id for r in train_rows if is_dedupable(dedup_text(r)) and fingerprint(dedup_text(r)) in fps]
    if bad:
        raise SystemExit(f"{len(bad)} training rows overlap the locked eval set, e.g. {bad[:5]}")
