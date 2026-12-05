"""The teacher: Muse Spark Open, served on Baseten behind an OpenAI-compatible endpoint.

The teacher writes surface text (agent traces, tickets, policies, paraphrases) and checks validity. It never
decides a label: every label comes from gold data or from how the row was constructed.

Config, from the environment or a .env file (never committed):
    BASETEN_API_KEY      required
    TEACHER_BASE_URL     default https://inference.baseten.co/v1
    TEACHER_MODEL        default meta-models/muse-spark-open

Every completion is cached on disk by a hash of its request, so a rerun of the build replays the same text.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable

DEFAULT_BASE_URL = "https://inference.baseten.co/v1"
DEFAULT_MODEL = "meta-models/muse-spark-open"
SERVICE = "baseten"


def load_env(path: Path) -> None:
    if path.exists():
        for line in path.read_text().splitlines():
            m = re.match(r"^\s*([A-Z_][A-Z0-9_]*)\s*=\s*(.*)\s*$", line)
            if m and m.group(1) not in os.environ:
                os.environ[m.group(1)] = m.group(2).strip().strip("'\"")


class Teacher:
    def __init__(self, cache_dir: Path, env_file: Path | None = None, max_workers: int = 32):
        if env_file:
            load_env(env_file)
        self.key = os.environ.get("BASETEN_API_KEY")
        if not self.key:
            raise SystemExit("BASETEN_API_KEY is not set (environment or .env file)")
        self.base = os.environ.get("TEACHER_BASE_URL", DEFAULT_BASE_URL).rstrip("/")
        self.model = os.environ.get("TEACHER_MODEL", DEFAULT_MODEL)
        self.cache_dir = cache_dir
        cache_dir.mkdir(parents=True, exist_ok=True)
        self.max_workers = max_workers
        self._lock = threading.Lock()
        self.usage = {"prompt_tokens": 0, "completion_tokens": 0, "calls": 0, "cached": 0, "failed": 0}
        self.scheme = os.environ.get("TEACHER_AUTH_SCHEME", "Api-Key")  # Baseten takes Api-Key; OpenAI clients send Bearer

    @property
    def name(self) -> str:
        return f"{SERVICE}: {self.model}"

    def _key(self, body: dict) -> Path:
        h = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
        return self.cache_dir / h[:2] / f"{h}.json"

    def complete(self, messages: list[dict], max_tokens: int = 8192, temperature: float = 1.0,
                 retries: int = 12, reasoning_effort: str = "low") -> str | None:
        # Spark Open always reasons; `low` keeps the reasoning short. The content field holds the answer alone.
        body = {"model": self.model, "messages": messages, "max_tokens": max_tokens, "temperature": temperature,
                "top_p": 1.0, "reasoning_effort": reasoning_effort}
        path = self._key(body)
        if path.exists():
            with self._lock:
                self.usage["cached"] += 1
            return json.loads(path.read_text())["text"]
        delay = 2.0
        for attempt in range(retries):
            req = urllib.request.Request(f"{self.base}/chat/completions", data=json.dumps(body).encode(), method="POST",
                                         headers={"Authorization": f"{self.scheme} {self.key}",
                                                  "Content-Type": "application/json"})
            try:
                with urllib.request.urlopen(req, timeout=600) as resp:
                    data = json.loads(resp.read())
                text = data["choices"][0]["message"].get("content") or ""
                u = data.get("usage") or {}
                with self._lock:
                    self.usage["calls"] += 1
                    self.usage["prompt_tokens"] += u.get("prompt_tokens", 0)
                    self.usage["completion_tokens"] += u.get("completion_tokens", 0)
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps({"request": body, "text": text, "usage": u}))
                return text
            except urllib.error.HTTPError as e:
                if e.code == 401 and attempt == 0:
                    with self._lock:
                        self.scheme = "Bearer" if self.scheme == "Api-Key" else "Api-Key"
                    continue
                if e.code in (400, 401, 403, 404):
                    raise SystemExit(f"teacher refused the request: HTTP {e.code} {e.read()[:300]!r}")
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, KeyError):
                pass
            time.sleep(delay)
            delay = min(delay * 2, 60)
        with self._lock:
            self.usage["failed"] += 1
        return None

    def map(self, fn: Callable[[Any], Any], items: list[Any]) -> list[Any]:
        with ThreadPoolExecutor(self.max_workers) as ex:
            return list(ex.map(fn, items))


def parse_json(text: str | None) -> Any:
    """The first JSON object or array in a completion (the endpoint has no JSON mode)."""
    if not text:
        return None
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip())
    for opener, closer in (("{", "}"), ("[", "]")):
        start = text.find(opener)
        end = text.rfind(closer)
        if start != -1 and end > start:
            try:
                return json.loads(text[start:end + 1])
            except json.JSONDecodeError:
                continue
    return None
