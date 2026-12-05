"""The files the standard decision runtimes read to serve a print: written from the print, nothing else to install.

    python -m kai_decider.decision_files --print prints/kai-decider-30b-glimmer.yaml --out <model dir> \
        [--decision-config <model dir>/decision_config.json]

- decision.json + decision_template.jinja, beside the safetensors: transformers' `pipeline("decision")` and
  `transformers serve` (POST /v1/systemone).
- the "systemone" template (systemone.jinja here) and the decision.* metadata of the GGUF: llama.cpp's granite-switch
  reader, which Ollama runs (POST /v1/systemone).

Both templates render the prompt the print was trained on (render.py inside the print's chat template, up to the
answer prefill), and the answer is the next token: the label of an option (render.answer_labels: A..Z, then the
two-letter codes that are one token, up to 255) over the options in the order the runtimes give them (a claim true
first, score levels lowest first, choice options in request order). Each runtime builds that label list itself:
llama.cpp from the decision type, transformers from decision.json.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from transformers import AutoTokenizer

from .prints import Print, load_print
from .render import BARE_NOUL, SYSTEM_PROMPT, TRIM, answer_labels
from .schema import QUESTION_TYPES

SENTINEL = "\x00KAI-USER-TEXT\x00"

# The user text of render.render_user, written in Jinja that both runtimes run (transformers' jinja2 environment and
# llama.cpp's own). {q_*} and {opt_*} name each runtime's variables.
_BODY = """\
{%- set bare = {"true": BARE_TRUE, "false": BARE_FALSE} -%}
{{- "## State\\n" -}}
{%- if state is string -%}{{- state | trim(TRIM_CHARS) -}}{%- else -%}{{- state | tojson(indent=1) -}}{%- endif -%}
{{- "\\n\\n## Question\\n" -}}
{%- if Q_INSTRUCTIONS is string -%}{{- Q_INSTRUCTIONS | trim(TRIM_CHARS) -}}
{%- elif Q_INSTRUCTIONS is none -%}{{- Q_ID -}}
{%- else -%}{{- Q_INSTRUCTIONS | tojson -}}{%- endif -%}
{{- "\\n\\n## Options" -}}
{%- for i in range(N_OPTIONS) -%}
{%- set key = OPT_KEY -%}
{%- set d = OPT_DESC -%}
{{- "\\n" ~ LABEL ~ ". " -}}
{%- if Q_TYPE == "score" -%}
{%- if d is string -%}{{- d -}}{%- else -%}{{- d | tojson -}}{%- endif -%}
{%- else -%}
{{- key -}}
{%- if d -%}{{- ": " -}}{%- if d is string -%}{{- d -}}{%- else -%}{{- d | tojson -}}{%- endif -%}
{%- elif Q_TYPE == "noul" -%}{{- ": " ~ bare[key] -}}
{%- endif -%}
{%- endif -%}
{%- endfor -%}
{{- "\\n\\nAnswer with one label." -}}"""

# Variables: transformers passes `state` and `question` (name, type, instructions, options, labels, descriptions);
# llama.cpp passes `id`, `type`, `instructions`, `state` and `options` ([{key, description, label}]).
_RUNTIMES = {
    "transformers": {"Q_ID": "question.name", "Q_TYPE": "question.type", "Q_INSTRUCTIONS": "question.instructions",
                     "N_OPTIONS": "question.options | length", "OPT_KEY": "question.options[i]",
                     "OPT_DESC": "question.descriptions[i]", "LABEL": "question.labels[i]"},
    "llama.cpp": {"Q_ID": "id", "Q_TYPE": "type", "Q_INSTRUCTIONS": "instructions", "N_OPTIONS": "options | length",
                  "OPT_KEY": "options[i].key", "OPT_DESC": "options[i].description",
                  "LABEL": "options[i].label"},
}


def _literal(text: str) -> str:
    """`text` as a Jinja string literal both runtimes read the same way."""
    if not text.isascii():
        raise ValueError("a decision template literal must be ASCII: llama.cpp's Jinja reads no \\u escapes")
    return json.dumps(text)


def chat_frame(pc: Print, tok) -> tuple[str, str]:
    """The print's prompt around the user text, up to the answer: the eval render of render.py (the model's own chat
    template, the print's template arguments, the answer prefill)."""
    msgs = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": SENTINEL}]
    text = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False, **pc.eval_template_kwargs)
    text += pc.answer_prefill
    if text.count(SENTINEL) != 1:
        raise ValueError(f"{pc.name}: the chat template does not place the user text exactly once")
    prefix, suffix = text.split(SENTINEL)
    return prefix, suffix


def template(pc: Print, tok, runtime: str) -> str:
    """The decision template of `runtime` ("transformers" or "llama.cpp") for this print."""
    prefix, suffix = chat_frame(pc, tok)
    body = _BODY.replace("BARE_TRUE", _literal(BARE_NOUL["true"])).replace("BARE_FALSE", _literal(BARE_NOUL["false"]))
    body = body.replace("TRIM_CHARS", _literal(TRIM))
    for name, expr in _RUNTIMES[runtime].items():
        body = body.replace(name, expr)
    return "{{- " + _literal(prefix) + " -}}\n" + body + "\n{{- " + _literal(suffix) + " -}}\n"


def decision_config(labels: list[str], temperatures: dict[str, float] | None = None) -> dict:
    """decision.json: the labels the print answers with (answer_labels), per question type, claims true first."""
    return {"labels": {t: list(labels) if t != "noul" else labels[:2] for t in QUESTION_TYPES},
            "temperature": {t: float(v) for t, v in (temperatures or {}).items()},
            "noul_options": ["true", "false"], "sanitize_control_tokens": True}


def gguf_metadata(arch: str, temperatures: dict[str, float] | None = None) -> dict[str, object]:
    """The decision.* keys llama.cpp reads (the systemone template goes in as tokenizer.chat_template.systemone)."""
    out: dict[str, object] = {f"{arch}.decision.type": "granite-switch"}
    for t, v in (temperatures or {}).items():
        out[f"{arch}.decision.temperature.{t}"] = float(v)
    return out


def write_files(pc: Print, tok, out: Path, temperatures: dict[str, float] | None = None) -> None:
    """Writes decision.json, decision_template.jinja and systemone.jinja (the GGUF's systemone template) to `out`."""
    out.mkdir(parents=True, exist_ok=True)
    (out / "decision.json").write_text(json.dumps(decision_config(answer_labels(tok), temperatures), indent=2) + "\n")
    (out / "decision_template.jinja").write_text(template(pc, tok, "transformers"))
    (out / "systemone.jinja").write_text(template(pc, tok, "llama.cpp"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--print", dest="print_path", required=True)
    ap.add_argument("--out", type=Path, required=True, help="the model directory (merged print)")
    ap.add_argument("--decision-config", type=Path, default=None,
                    help="decision_config.json of the eval runner's calibration (its per-type temperatures)")
    a = ap.parse_args()
    pc = load_print(a.print_path)
    tok = AutoTokenizer.from_pretrained(pc.hub_id, revision=pc.revision)
    write_files(pc, tok, a.out, json.loads(a.decision_config.read_text())["temperature"] if a.decision_config else None)
    print(f"wrote decision.json, decision_template.jinja and systemone.jinja to {a.out}")


if __name__ == "__main__":
    main()
