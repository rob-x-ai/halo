"""The data gate: checks a built dataset and its per-seed exports before any training run.

    python -m kai_decider.data.qa --data ../../data/v1 [--export ../../data/export/v1-glimmer] [--samples 6]

Each check passes, warns or fails; the report goes to <data>/qa.json, rendered samples of every family and subtask to
<data>/qa-samples.txt (read them), and the process exits non-zero when any check fails.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import chisquare
from transformers import AutoTokenizer

from ..prints import load_print
from ..render import SYSTEM_PROMPT, answer_labels, render_messages
from ..schema import FAMILIES, Row, sampled_answer, validate
from .build import TEST_CAP, TRAIN_CAP
from .common import read_rows, rng_for
from .public_typed import PER_SOURCE, WIDE_PER_SOURCE
from .split import NearDupIndex, dedup_text, file_sha, fingerprint, is_dedupable

BENCHES = ("typed-decisions", "opendecisions", "jevbench", "decisionpivot", "bev")
DI_MIN_BENCHMARKS = 37  # the public suite of the Decision Index 0.3
LABEL_METHOD = {"typed": "constructed", "typed_public": "gold"}
NOUL_TRUE_RANGE = (0.35, 0.65)
POSITION_ALPHA = 1e-3  # family-wise level of the answer-position uniformity tests, Bonferroni-split across them
POSITION_BANDS = 10  # relative-position bands pooling the option counts too sparse to test alone
LEAK_MAX = 0.02  # share of typed rows whose correct option description appears verbatim in the state
LEAK_MIN_CHARS = 24


class Report:
    def __init__(self) -> None:
        self.checks: list[dict] = []

    def add(self, name: str, status: str, **detail) -> None:
        assert status in ("pass", "warn", "fail")
        self.checks.append({"check": name, "status": status, **detail})
        print(f"[{status.upper():4}] {name}" + (f"  {json.dumps(detail, ensure_ascii=False)[:600]}" if detail else ""),
              flush=True)

    def ok(self, name: str, cond: bool, *, warn: bool = False, **detail) -> None:
        self.add(name, "pass" if cond else ("warn" if warn else "fail"), **detail)

    @property
    def failed(self) -> list[str]:
        return [c["check"] for c in self.checks if c["status"] == "fail"]


def _desc(option: str) -> str:
    """The description part of a keyed option ("key: description"), or the option itself."""
    return option.split(": ", 1)[1] if ": " in option else option


def check_rows(rep: Report, splits: dict[str, list[Row]]) -> None:
    bad = []
    for rs in splits.values():
        for r in rs:
            try:
                validate(r)
            except ValueError as e:
                bad.append(str(e))
    rep.ok("rows valid", not bad, invalid=len(bad), examples=bad[:5])
    ids = Counter(r.id for rs in splits.values() for r in rs)
    dup = [i for i, c in ids.items() if c > 1]
    rep.ok("row ids unique across splits", not dup, duplicates=len(dup), examples=dup[:5])
    for key in ("group", "pair_id"):
        seen = {name: {getattr(r, key) for r in rs if getattr(r, key)} for name, rs in splits.items()}
        cross = {f"{a}&{b}": len(seen[a] & seen[b]) for a, b in (("train", "test"), ("train", "calib"), ("calib", "test"))}
        rep.ok(f"{key}s disjoint across splits", not any(cross.values()), overlaps=cross)
    lm = [f"{r.family}:{r.label_method}" for rs in splits.values() for r in rs
          if r.family in LABEL_METHOD and r.label_method != LABEL_METHOD[r.family]]
    rep.ok("typed label methods (constructed / gold)", not lm, wrong=Counter(lm).most_common(5))
    lic = Counter(r.license for rs in splits.values() for r in rs if not r.license.strip())
    rep.ok("every row has a license", not lic, missing=sum(lic.values()))


def check_lock(rep: Report, data: Path, splits: dict[str, list[Row]]) -> dict:
    lock = json.loads((data / "lock.json").read_text())
    mism = {n: f for n, f in lock["files"].items()
            if f["sha256"] != file_sha(data / f"{n}.jsonl") or f["rows"] != len(splits[n])}
    rep.ok("lock matches files", not mism, mismatched=list(mism))
    fps = set(lock["eval_fingerprints"])
    want = {fingerprint(dedup_text(r)) for n in ("test", "calib") for r in splits[n] if is_dedupable(dedup_text(r))}
    rep.ok("lock eval fingerprints = test + calib", fps == want, lock=len(fps), files=len(want))
    hit = [r.id for r in splits["train"] if is_dedupable(dedup_text(r)) and fingerprint(dedup_text(r)) in fps]
    rep.ok("no train row in the eval fingerprints", not hit, hits=len(hit), examples=hit[:5])
    bo = lock.get("dropped_train_benchmark_overlap") or {}
    idx = bo.get("indexed", {})
    di = {b: n for b, n in idx.items() if b.startswith("decision-index/")}
    rep.ok("benchmark decontamination ran on all five", all(idx.get(b, 0) > 0 for b in BENCHES), indexed=idx,
           dropped=bo.get("dropped_by_source"))
    rep.ok(f"benchmark decontamination ran on the Decision Index ({DI_MIN_BENCHMARKS}+ benchmarks)",
           len(di) >= DI_MIN_BENCHMARKS and all(di.values()), benchmarks=len(di), items=sum(di.values()))
    return lock


def check_near_dups(rep: Report, splits: dict[str, list[Row]]) -> None:
    """Re-runs the train/eval near-duplicate check over the written files."""
    idx = NearDupIndex()
    for n in ("test", "calib"):
        for r in splits[n]:
            idx.add(dedup_text(r))
    hits = Counter(r.family for r in splits["train"] if idx.hits(dedup_text(r)))
    rep.ok("no train row near-duplicates an eval row", not hits, by_family=dict(hits))
    exact = Counter(fingerprint(r.state + "\x1f" + r.question + "\x1f" + "\x1f".join(r.options)) for r in splits["train"])
    dups = sum(c - 1 for c in exact.values() if c > 1)
    rep.ok("train rows unique (state, question, options)", dups <= 0.005 * len(splits["train"]), warn=True,
           duplicate_rows=dups)


def check_mix(rep: Report, splits: dict[str, list[Row]]) -> None:
    train = splits["train"]
    fam = Counter(r.family for r in train)
    rep.ok("every family in train", set(fam) == set(FAMILIES), train=dict(fam), missing=sorted(set(FAMILIES) - set(fam)))
    short = {f: f"{fam.get(f, 0)}/{c}" for f, c in TRAIN_CAP.items() if fam.get(f, 0) < 0.5 * c}
    rep.ok("train families at least half their cap", not short, warn=True, short=short)
    test = Counter(r.family for r in splits["test"])
    short = {f: f"{test.get(f, 0)}/{c}" for f, c in TEST_CAP.items() if test.get(f, 0) < 0.5 * c}
    rep.ok("test families at least half their cap", not short, warn=True, short=short)
    rep.ok("subtasks", True, train=dict(sorted(Counter(f"{r.family}/{r.subtask}" for r in train).items())),
           test=dict(sorted(Counter(f"{r.family}/{r.subtask}" for r in splits["test"]).items())))


def check_labels(rep: Report, splits: dict[str, list[Row]]) -> None:
    train = splits["train"]
    for f in ("tool_gating", "policy_verdict"):
        c = Counter(r.answer for r in train if r.family == f)
        if c:
            rep.ok(f"{f} classes balanced", max(c.values()) <= 1.16 * min(c.values()), classes=dict(sorted(c.items())))
    for sub in sorted({r.subtask for r in train if r.family in ("typed", "typed_public")}):
        rs = [r for r in train if r.subtask == sub]
        fam = rs[0].family
        if sub.endswith("noul"):
            t = sum(r.answer == 0 for r in rs) / len(rs)
            rep.ok(f"{fam}/{sub} true share", NOUL_TRUE_RANGE[0] <= t <= NOUL_TRUE_RANGE[1], warn=fam == "typed_public",
                   true_share=round(t, 3), rows=len(rs))
        elif sub.endswith("score"):
            by_n: dict[int, Counter] = defaultdict(Counter)
            for r in rs:
                by_n[len(r.options)][r.answer] += 1
            empty = {n: [i for i in range(n) if not c[i]] for n, c in by_n.items() if len(c) < n and sum(c.values()) >= 50}
            rep.ok(f"{fam}/{sub} every level answered", not empty, warn=fam == "typed_public", empty=empty,
                   levels={n: dict(sorted(c.items())) for n, c in sorted(by_n.items())})
        else:
            rep.ok(f"{fam}/{sub} options", True, n_options=dict(sorted(Counter(len(r.options) for r in rs).items())))
    soft = Counter(r.family for r in train if r.label_dist is not None)
    rep.ok("soft-labelled train rows", True, by_family=dict(soft))


def check_typed(rep: Report, splits: dict[str, list[Row]]) -> None:
    typed = [r for rs in splits.values() for r in rs if r.family == "typed"]
    if not typed:
        rep.add("typed rows present", "fail")
        return
    leaks, distractor_leaks, n = 0, 0, 0
    examples = []
    for r in typed:
        st = r.state.lower()
        right = _desc(r.options[r.answer]).lower().strip()
        if len(right) >= LEAK_MIN_CHARS:
            n += 1
            if right in st:
                leaks += 1
                if len(examples) < 5:
                    examples.append(r.id)
            distractor_leaks += any(len(_desc(o)) >= LEAK_MIN_CHARS and _desc(o).lower().strip() in st
                                    for i, o in enumerate(r.options) if i != r.answer)
    share = leaks / max(n, 1)
    rep.ok("typed: correct option text not copied into the state", share <= LEAK_MAX, share=round(share, 4),
           distractor_share=round(distractor_leaks / max(n, 1), 4), rows_checked=n, examples=examples)
    key_hits, key_n = 0, 0
    for r in typed:
        if r.subtask != "typed_choice":
            continue
        key = r.options[r.answer].split(": ", 1)[0]
        if len(key) >= 4:
            key_n += 1
            key_hits += bool(re.search(r'"[^"]*"\s*:\s*"' + re.escape(key) + r'"', r.state))
    rep.ok("typed: choice key not a field value in the state", key_hits <= LEAK_MAX * max(key_n, 1), warn=True,
           rows=key_hits, of=key_n)
    ref = sum(bool(re.search(r"syn-typ", r.state, re.I)) for r in typed)
    rep.ok("typed: no request reference in any state", ref == 0, rows=ref)
    per_case = Counter(r.meta.get("case") for r in typed)
    rep.ok("typed: at least 3 questions per record", min(per_case.values()) >= 3, cases=len(per_case),
           questions_per_case=dict(sorted(Counter(per_case.values()).items())))
    style = Counter(f"{r.meta.get('style')}/{r.meta.get('language')}" for r in typed)
    clarity = Counter(r.meta.get("clarity") for r in typed)
    rep.ok("typed: styles, languages, clarity", True, style=dict(style), clarity=dict(clarity),
           bare_noul=sum(bool(r.meta.get("bare")) for r in typed))
    held = {n: sum(bool(r.meta.get("unseen_workflow")) for r in rs) for n, rs in splits.items()}
    rep.ok("typed: held-out workflows only in eval", held["train"] == 0, rows=held)
    lens = np.array([len(r.state) for r in typed])
    rep.ok("typed: state length (chars)", True, p5_p50_p95=np.percentile(lens, [5, 50, 95]).round().tolist())


def check_public_typed(rep: Report, splits: dict[str, list[Row]]) -> None:
    rs = [r for s in splits.values() for r in s if r.family == "typed_public"]
    if not rs:
        rep.add("typed_public rows present", "fail")
        return
    per = Counter(r.meta.get("ts_source") for r in rs if len(r.options) <= 26)
    per_wide = Counter(r.meta.get("ts_source") for r in rs if len(r.options) > 26)
    rep.ok(f"typed_public: at most {PER_SOURCE} rows per source", max(per.values()) <= PER_SOURCE, sources=len(per),
           max=max(per.values()))
    rep.ok(f"typed_public: at most {WIDE_PER_SOURCE} rows past 26 options per source",
           max(per_wide.values(), default=0) <= WIDE_PER_SOURCE, sources=dict(per_wide.most_common()))
    train = [r for r in splits["train"] if r.family == "typed_public"]
    flat = [r for r in train if r.meta.get("layout") == "flat"]
    keyed_ok = all(o.split(": ", 1)[0] == (chr(65 + i) if len(r.options) <= 26 else f"option_{i}")
                   for r in flat if r.keyed for i, o in enumerate(r.options))
    rep.ok("typed_public: flat layout, keys follow positions", bool(flat) and keyed_ok, flat_share=round(len(flat) / len(train), 3),
           empty_state=sum(r.state == "" for r in flat), keyed=sum(r.keyed for r in flat),
           options_hist=dict(Counter(min(len(r.options) // 26, 9) * 26 for r in train)))
    rep.ok("typed_public: licenses", True, licenses=dict(Counter(r.license for r in rs).most_common(12)),
           variants=dict(Counter(r.meta.get("variant") for r in rs)))


def _position_p_values(pos: dict[int, Counter]) -> dict[str, float]:
    """Chi-square p-values of answer positions against uniform: per option count with at least 5 expected answers per
    position, and one test of the sparser counts pooled into POSITION_BANDS bands of relative position k/n, each band
    expected in proportion to the positions it holds."""
    out: dict[str, float] = {}
    pooled_obs, pooled_exp = np.zeros(POSITION_BANDS), np.zeros(POSITION_BANDS)
    for n, c in sorted(pos.items()):
        tot = sum(c.values())
        obs = np.array([c[i] for i in range(n)], dtype=float)
        if tot >= 5 * n:
            out[str(n)] = round(float(chisquare(obs).pvalue), 6)
            continue
        band = np.arange(n) * POSITION_BANDS // n
        np.add.at(pooled_obs, band, obs)
        np.add.at(pooled_exp, band, tot / n)
    if pooled_exp.sum():
        keep = pooled_exp > 0
        out["pooled"] = round(float(chisquare(pooled_obs[keep], pooled_exp[keep]).pvalue), 6)
    return out


def check_render(rep: Report, splits: dict[str, list[Row]], seeds: list[int], labels: list[str]) -> None:
    """Label targets, answer-position balance and soft-label draws, from the rows themselves (any seed)."""
    train = splits["train"]
    for seed in seeds:
        pos: dict[int, Counter] = defaultdict(Counter)
        wrong = 0
        for r in train:
            msgs, perm = render_messages(r, seed, with_answer=True, labels=labels)
            k = labels.index(msgs[-1]["content"])
            wrong += perm[k] != sampled_answer(r, seed)
            if not r.ordinal:
                pos[len(r.options)][k] += 1
        p_values = _position_p_values(pos)
        rep.ok(f"seed {seed}: target label = the drawn answer", wrong == 0, wrong=wrong)
        rep.ok(f"seed {seed}: answer position uniform (shuffled rows)",
               min(p_values.values()) >= POSITION_ALPHA / len(p_values),
               alpha_per_test=POSITION_ALPHA / len(p_values), p_by_n_options=p_values)
    soft = [r for r in train if r.label_dist is not None]
    if soft and len(seeds) > 1:
        varied = sum(len({sampled_answer(r, s) for s in seeds}) > 1 for r in soft)
        expect = float(np.mean([1 - sum(p ** len(seeds) for p in r.label_dist) for r in soft]))
        rep.ok("soft labels drawn per seed", abs(varied / len(soft) - expect) < 0.05, varied_share=round(varied / len(soft), 3),
               expected=round(expect, 3), soft_rows=len(soft))


def check_exports(rep: Report, splits: dict[str, list[Row]], export: Path, labels: list[str]) -> list[int]:
    seeds = []
    for d in sorted(p for p in export.glob("s*") if (p / "train.jsonl").exists()):
        meta = json.loads((d / "export.json").read_text())
        seed = int(meta["seed"])
        seeds.append(seed)
        rep.ok(f"export s{seed}: the print's answer labels", meta.get("labels") == labels, n_labels=len(labels))
        dropped = sum(v for k, v in meta.get("dropped_too_long", {}).items() if k != "replay")
        dropped += sum(meta.get("dropped_control_tokens", {}).values())
        train = iter(splits["train"])
        n_lines, skipped, mismatch, cols = 0, 0, 0, Counter()
        with (d / "train.jsonl").open() as f:
            for line in f:
                ex = json.loads(line)
                n_lines += 1
                cols[json.dumps({k: v for k, v in ex.items() if k != "messages"}, sort_keys=True)] += 1
                if n_lines > meta["rows"]:  # replay examples follow the rows
                    continue
                while True:
                    r = next(train, None)
                    if r is None:
                        mismatch += 1
                        break
                    msgs, _ = render_messages(r, seed, with_answer=True, labels=labels)
                    if msgs == ex["messages"]:
                        break
                    skipped += 1
        skipped += sum(1 for _ in train)
        ok = mismatch == 0 and skipped == dropped and n_lines == meta["rows"] + meta.get("replay_rows", 0)
        rep.ok(f"export s{seed}: every line is its train row, rendered", ok, lines=n_lines, rows=meta["rows"],
               replay=meta.get("replay_rows", 0), rows_not_exported=skipped, dropped_too_long=dropped,
               unmatched_lines=mismatch)
        rep.ok(f"export s{seed}: rows spelling a control token, dropped", True, dropped=meta.get("dropped_control_tokens"))
        rep.ok(f"export s{seed}: drops for length under 0.5%", dropped <= 0.005 * len(splits["train"]),
               dropped=meta.get("dropped_too_long"), tokens_p50_p95_p99_max=meta.get("tokens_p50_p95_p99_max"),
               max_tokens=meta.get("max_tokens"))
        rep.ok(f"export s{seed}: one set of row columns", len(cols) == 1, columns=list(cols))
        with (d / "train.jsonl").open() as f:
            first = json.loads(f.readline())["messages"]
        rep.ok(f"export s{seed}: system prompt", first[0]["content"] == SYSTEM_PROMPT)
    rep.ok("per-seed exports found", bool(seeds), warn=True, seeds=seeds)
    return seeds


def dump_samples(splits: dict[str, list[Row]], out: Path, k: int, labels: list[str]) -> None:
    by_sub: dict[str, list[Row]] = defaultdict(list)
    for r in splits["train"]:
        by_sub[f"{r.family}/{r.subtask}"].append(r)
    with out.open("w") as f:
        for sub in sorted(by_sub):
            rs = by_sub[sub]
            rng = rng_for("qa-samples", sub)
            for r in rng.sample(rs, min(k, len(rs))):
                msgs, perm = render_messages(r, 0, with_answer=True, labels=labels)
                f.write(f"{'=' * 100}\n{sub}  id={r.id}  source={r.source}  label={r.label_method}  "
                        f"answer={r.options[r.answer]!r}  target={msgs[-1]['content']}"
                        f"{'  dist=' + str([round(p, 2) for p in r.label_dist]) if r.label_dist else ''}\n"
                        f"meta={json.dumps({x: y for x, y in r.meta.items() if x != 'dedup_text'}, ensure_ascii=False)}\n"
                        f"{'-' * 100}\n{msgs[1]['content']}\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--print", dest="print_path", required=True, help="the print the exports are for")
    ap.add_argument("--export", type=Path, default=None, help="folder of per-seed exports (s0/, s1/, ...)")
    ap.add_argument("--samples", type=int, default=6, help="rendered samples per family/subtask")
    a = ap.parse_args()

    splits = {n: read_rows(a.data / f"{n}.jsonl") for n in ("train", "calib", "test")}
    pc = load_print(a.print_path)
    labels = answer_labels(AutoTokenizer.from_pretrained(pc.hub_id, revision=pc.revision))
    rep = Report()
    check_rows(rep, splits)
    check_lock(rep, a.data, splits)
    check_near_dups(rep, splits)
    check_mix(rep, splits)
    check_labels(rep, splits)
    check_typed(rep, splits)
    check_public_typed(rep, splits)
    rep.ok("every row fits the print's labels", max(len(r.options) for s in splits.values() for r in s) <= len(labels),
           n_labels=len(labels))
    seeds = check_exports(rep, splits, a.export, labels) if a.export else []
    check_render(rep, splits, seeds or [0, 1, 2], labels)
    dump_samples(splits, a.data / "qa-samples.txt", a.samples, labels)
    (a.data / "qa.json").write_text(json.dumps({"failed": rep.failed, "checks": rep.checks}, indent=1, ensure_ascii=False))
    print(json.dumps({"failed": rep.failed, "warnings": [c["check"] for c in rep.checks if c["status"] == "warn"]}))
    raise SystemExit(1 if rep.failed else 0)


if __name__ == "__main__":
    main()
