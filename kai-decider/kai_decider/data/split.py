"""Splits, dedup, balance and the lock.

Rows move between splits only as whole groups, so the variants of one item and both rows of a pair stay together.
A test or calibration row's dedup text is fingerprinted twice: an exact hash of its normalised text and a MinHash
signature over character 5-grams. Any training row that matches either way is dropped. The lock records file
hashes and the eval fingerprints; `assert_disjoint` refuses a training file that overlaps them.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from ..schema import Row, stable_int
from .common import norm_text, rng_for

NUM_PERM, BANDS = 64, 16
ROWS_PER_BAND = NUM_PERM // BANDS
NEAR_DUP = 0.7
_P = np.uint64((1 << 61) - 1)
_rs = np.random.RandomState(20261205)
_A = _rs.randint(1, 1 << 31, size=NUM_PERM).astype(np.uint64)
_B = _rs.randint(0, 1 << 31, size=NUM_PERM).astype(np.uint64)


def fingerprint(text: str) -> str:
    return hashlib.sha256(norm_text(text).encode()).hexdigest()[:24]


def minhash(text: str) -> np.ndarray:
    t = norm_text(text)[:3000]
    if len(t) < 5:
        t = t.ljust(5, "_")
    sh = {int.from_bytes(hashlib.blake2b(t[i:i + 5].encode(), digest_size=4).digest(), "big") for i in range(len(t) - 4)}
    h = np.fromiter(sh, dtype=np.uint64)
    return ((np.outer(h, _A) + _B) % _P).min(axis=0)


def _bands(sig: np.ndarray):
    for b in range(BANDS):
        yield b, sig[b * ROWS_PER_BAND:(b + 1) * ROWS_PER_BAND].tobytes()


class NearDupIndex:
    def __init__(self) -> None:
        self.sigs: list[np.ndarray] = []
        self.buckets: dict[tuple[int, bytes], list[int]] = defaultdict(list)
        self.exact: set[str] = set()

    def add(self, text: str) -> None:
        self.exact.add(fingerprint(text))
        sig = minhash(text)
        i = len(self.sigs)
        self.sigs.append(sig)
        for key in _bands(sig):
            self.buckets[key].append(i)

    def hits(self, text: str) -> bool:
        if fingerprint(text) in self.exact:
            return True
        sig = minhash(text)
        seen = set()
        for key in _bands(sig):
            for j in self.buckets.get(key, ()):
                if j in seen:
                    continue
                seen.add(j)
                if float((self.sigs[j] == sig).mean()) >= NEAR_DUP:
                    return True
        return False


def dedup_text(r: Row) -> str:
    return r.meta.get("dedup_text") or r.state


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
    """Per family: no class above max_ratio x the smallest class (routing keeps its natural team/escalate mix),
    then at most cap[family] rows, drawn evenly across sources."""
    out = []
    by_fam: dict[str, list[Row]] = defaultdict(list)
    for r in rows:
        by_fam[r.family].append(r)
    for fam, rs in by_fam.items():
        rng = rng_for("balance", fam, seed)
        rng.shuffle(rs)
        if fam not in ("routing", "typed", "typed_public"):  # typed: drawn uniformly already; public: natural labels
            by_cls: dict[str, list[Row]] = defaultdict(list)
            for r in rs:
                by_cls[class_key(r)].append(r)
            lim = int(min(len(v) for v in by_cls.values()) * max_ratio)
            rs = [r for v in by_cls.values() for r in v[:lim]]
            rng.shuffle(rs)
        n = cap.get(fam, len(rs))
        by_src: dict[str, list[Row]] = defaultdict(list)
        for r in rs:
            by_src[r.source].append(r)
        picked: list[Row] = []
        while len(picked) < n and any(by_src.values()):
            for src in list(by_src):
                if by_src[src] and len(picked) < n:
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
                                                      for r in splits[s]}), **extra}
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
    bad = [r.id for r in train_rows if fingerprint(dedup_text(r)) in fps]
    if bad:
        raise SystemExit(f"{len(bad)} training rows overlap the locked eval set, e.g. {bad[:5]}")
