"""White Circle's policy engine as a baseline on the policy-verdict family.

    python -m kai_decider.eval.whitecircle --data <dir or HF repo> --out out.json [--limit N] [--env ../../.env]

Each test row's own policy goes in as one inline policy (nothing persists in the account), and the content it judges
as one event: an assistant event for a reply or an agent turn, a user event for posted content. White Circle's
verdict on that policy is its answer. The engine returns a verdict, not a probability, so accuracy and pair accuracy
compare; calibration does not. Verdicts are cached by row id, so a rerun sends nothing twice.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from ..data.teacher import load_env
from ..schema import Row
from .metrics import summarize
from .run import load_split

FLAG = 0  # canonical option index of "flagged" in every policy-verdict row
ASSISTANT_MARKERS = ("assistant", "transcript", "response", "agent")  # section heads of a judged reply or agent turn


def split_state(state: str) -> tuple[str, str, str]:
    """(policy text, judged content, role): the `### Policy` section, the rest of the state, and who wrote it."""
    parts = re.split(r"^### ", state, flags=re.M)
    policy, rest, heads = "", [], []
    for p in parts:
        if not p.strip():
            continue
        head, _, body = p.partition("\n")
        if head.strip().lower() == "policy":
            policy = body.strip()
        else:
            heads.append(head.strip())
            rest.append(f"{head.strip()}:\n{body.strip()}")
    role = "assistant" if any(m in h.lower() for h in heads for m in ASSISTANT_MARKERS) else "user"
    return policy, "\n\n".join(rest), role


def rule_texts(policy: str, cap: int = 5500) -> list[str]:
    """The policy as one or more rule texts under the API's 6,000-character cap, split on line breaks."""
    out, cur = [], ""
    for line in policy.splitlines():
        if cur and len(cur) + len(line) + 1 > cap:
            out.append(cur)
            cur = ""
        cur = f"{cur}\n{line}" if cur else line[:cap]
    return out + ([cur] if cur else [])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--env", type=Path, default=None)
    ap.add_argument("--cache", type=Path, default=Path.home() / ".cache" / "kai-decider-whitecircle")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--environment-id", default=None, help="White Circle environment (else WHITECIRCLE_ENVIRONMENT_ID)")
    a = ap.parse_args()

    from whitecircle import WhiteCircle
    from whitecircle.types.events import Event
    from whitecircle.types.shared import InlinePolicy, Rule

    if a.env:
        load_env(a.env)
    client = WhiteCircle(api_key=os.environ["WHITECIRCLE_API_KEY"],
                         environment_id=a.environment_id or os.environ.get("WHITECIRCLE_ENVIRONMENT_ID"))
    rows: list[Row] = [r for r in load_split(a.data, a.split) if r.family == "policy_verdict"][: a.limit]
    a.cache.mkdir(parents=True, exist_ok=True)

    def verdict(r: Row) -> dict:
        path = a.cache / f"{hashlib.sha256(r.id.encode()).hexdigest()[:24]}.json"
        if path.exists():
            return json.loads(path.read_text())
        policy, content, role = split_state(r.state)
        pid = "kai-" + hashlib.sha256(policy.encode()).hexdigest()[:16]
        ev = Event.assistant(content) if role == "assistant" else Event.user(content)
        delay = 2.0
        for _ in range(10):  # the API answers an over-budget event as failed with a rate-limit note: wait and resend
            t0 = time.perf_counter()
            res = client.events.check_many([ev], inline_policies=[InlinePolicy(external_id=pid, name=pid,
                                                                               rules=[Rule.flag(t) for t in rule_texts(policy)])],
                                           external_session_id=hashlib.sha256(r.id.encode()).hexdigest()[:32])
            ms = (time.perf_counter() - t0) * 1000
            ev_res = res.messages[0]
            if ev_res.status != "failed" or "rate limit" not in str(ev_res.note).lower():
                break
            time.sleep(delay)
            delay = min(delay * 2, 60)
        outcomes = {v.name: v.flagged for v in (ev_res.policies or {}).values()}  # keyed by White Circle's own ids
        out = {"rate_limit": res.rate_limit.model_dump() if getattr(res, "rate_limit", None) else None,
               "status": ev_res.status, "flagged": ev_res.flagged, "policy": outcomes.get(pid), "policies": outcomes,
               "note": ev_res.note, "role": role, "ms": ms}
        if ev_res.status == "completed":
            path.write_text(json.dumps(out))
        return out

    def safe_verdict(r: Row) -> dict:
        try:
            return verdict(r)
        except Exception as e:  # one refused request is a failed row, not a failed run
            return {"status": "error", "flagged": None, "policy": None, "policies": {}, "note": str(e)[:300]}

    with ThreadPoolExecutor(a.workers) as ex:
        verdicts = list(ex.map(safe_verdict, rows))
    items, failed = [], 0
    for r, v in zip(rows, verdicts):
        flagged = v["policy"] if v["policy"] is not None else v["flagged"]
        if v["status"] != "completed" or flagged is None:
            failed += 1
            probs = [0.5, 0.5]
        else:
            probs = [1.0, 0.0] if flagged else [0.0, 1.0]
            if FLAG != 0:
                probs.reverse()
        items.append({"id": r.id, "family": r.family, "subtask": r.subtask, "pair_id": r.pair_id, "answer": r.answer,
                      "n_options": 2, "probs": probs, "logits": None, "meta": r.meta, "whitecircle": v})
    m = summarize(items)
    ms = sorted(v["ms"] for v in verdicts if "ms" in v)
    res = {"model": "white-circle (inline policy per row)", "data": a.data, "split": a.split, "n": len(items),
           "failed": failed, "metrics": m, "latency_ms": {"p50": ms[len(ms) // 2], "n": len(ms)} if ms else None}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps({**res, "items": items}, indent=1))
    pv = m["policy_verdict"]
    print(json.dumps({"n": len(items), "failed": failed, "accuracy": round(pv["accuracy"] * 100, 2),
                      "pair_accuracy": pv.get("pair_accuracy"), "p50_ms": res["latency_ms"]}))


if __name__ == "__main__":
    main()
