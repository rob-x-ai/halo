"""Scores models on the locked held-out set on Modal, every model on the same GPU type (H200) for comparable latency.

    KAI_DATA=../../data/v1 modal run --detach modal_jobs/eval_app.py --which glimmer-base --seed 0
    modal run --detach modal_jobs/eval_app.py --which all-baselines --limit 600

Results land in the `kai-results` volume as <tag>-<which>-s<seed>.json, with every row's probabilities.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import modal

REPO = Path(__file__).resolve().parent.parent
# Data and secrets live outside the repo, next to the private copy (KAI_DATA_ROOT overrides).
DATA_ROOT = Path(os.environ.get("KAI_DATA_ROOT", REPO.parent.parent / "data"))
DATA = os.environ.get("KAI_DATA", str(DATA_ROOT / "v1"))
TAG = os.environ.get("KAI_TAG", Path(DATA).name)
GPU = os.environ.get("KAI_EVAL_GPU", "H200")
GPU_LIMIT = int(os.environ.get("KAI_GPU_LIMIT", "10"))  # GPUs this launch may hold at once (one per job)
PRINT = "prints/kai-decider-30b-glimmer.yaml"

app = modal.App("kai-decider-eval")
hf_cache = modal.Volume.from_name("kai-hf-cache", create_if_missing=True)
results = modal.Volume.from_name("kai-results", create_if_missing=True)
train_vol = modal.Volume.from_name("kai-train", create_if_missing=True, version=2)  # merged prints, read-only here
VOLS = {"/cache/hf": hf_cache, "/results": results, "/mnt/kai": train_vol}
ENV = {"HF_HOME": "/cache/hf", "HF_XET_HIGH_PERFORMANCE": "1", "TOKENIZERS_PARALLELISM": "false",
       "PYTHONPATH": "/root/kai"}


def _with_code(img: modal.Image) -> modal.Image:
    return (img.env(ENV)
            .add_local_dir(REPO / "kai_decider", "/root/kai/kai_decider", ignore=["**/._*", "**/__pycache__"])
            .add_local_dir(REPO / "prints", "/root/kai/prints", ignore=["**/._*"])
            .add_local_dir(DATA, "/data", ignore=["**/._*"]))


hf_base = modal.Image.debian_slim(python_version="3.12").pip_install(
    "torch>=2.8", "transformers==5.24.1", "accelerate", "datasets", "numpy", "pyyaml", "huggingface_hub")
hf_image = _with_code(hf_base)
general_image = _with_code(hf_base.pip_install("lm-eval[ifeval]==0.4.13"))
strands_image = _with_code(modal.Image.debian_slim(python_version="3.12").pip_install(
    "strands-decider==0.4.0", "transformers==5.24.1", "datasets", "numpy", "pyyaml"))
pplx_image = _with_code(modal.Image.debian_slim(python_version="3.12").pip_install(
    "torch==2.14.0", "torchvision==0.29.0", "transformers==5.17.0", "safetensors==0.8.0", "pillow==12.3.0",
    "huggingface-hub==1.31.0", "datasets", "numpy", "pyyaml"))

MODELS = {
    # which: (scorer, model id, image)
    "glimmer-base": ("hf", "meta-models/Muse-Glimmer-30B", "hf"),
    "strands-v2-e2b": ("strands", "StrandsAgents/strands-decider-E2B-gemma4-v2-2611", "strands"),
    "strands-v2-e4b": ("strands", "StrandsAgents/strands-decider-E4B-gemma4-v2-2611", "strands"),
    "strands-v2-12b": ("strands", "StrandsAgents/strands-decider-12B-gemma4-v2-2611", "strands"),
    "strands-v2-26b-a4b": ("strands", "StrandsAgents/strands-decider-26B-A4B-gemma4-v2-2611", "strands"),
    "strands-v2-31b": ("strands", "StrandsAgents/strands-decider-31B-gemma4-v2-2611", "strands"),
    "strands-v1-26b-a4b": ("strands", "StrandsAgents/strands-decider-26B-A4B-gemma4-v1-2610", "strands"),
    "strands-v1-2b-qwen35": ("strands", "StrandsAgents/strands-decider-2B-qwen3.5-v1-2610", "strands"),
    "pplx-v1.3": ("pplx", "perplexity-ai/pplx-decider-v1.3", "pplx"),
}


def _run(scorer: str, model: str, seed: int, limit: int | None, latency: int, out: str, fit_t: bool) -> str:
    cmd = [sys.executable, "-m", "kai_decider.eval.run", "--print", PRINT, "--scorer", scorer, "--model", model,
           "--data", "/data", "--seed", str(seed), "--latency", str(latency), "--out", f"/results/{out}"]
    if limit:
        cmd += ["--limit", str(limit)]
    if fit_t:
        cmd += ["--fit-temperature-on", "calib"]
    train_vol.reload()
    p = subprocess.run(cmd, cwd="/root/kai", capture_output=True, text=True)
    print(p.stderr[-4000:], file=sys.stderr)
    results.commit()
    hf_cache.commit()
    if fit_t and model.startswith("/mnt/kai/"):
        train_vol.commit()  # decision_config.json written beside the merged print
    if p.returncode:
        raise RuntimeError(f"eval failed ({p.returncode}): {p.stderr[-2000:]}")
    return p.stdout.strip().splitlines()[-1]


KW = dict(gpu=GPU, volumes=VOLS, timeout=4 * 3600, secrets=[])


@app.function(image=hf_image, **KW)
def eval_hf(model: str, seed: int, limit: int | None, latency: int, out: str, fit_t: bool) -> str:
    return _run("hf", model, seed, limit, latency, out, fit_t)


@app.function(image=strands_image, **KW)
def eval_strands(model: str, seed: int, limit: int | None, latency: int, out: str, fit_t: bool) -> str:
    return _run("strands", model, seed, limit, latency, out, fit_t)


@app.function(image=pplx_image, **KW)
def eval_pplx(model: str, seed: int, limit: int | None, latency: int, out: str, fit_t: bool) -> str:
    return _run("pplx", model, seed, limit, latency, out, fit_t)


@app.function(image=general_image, **KW)
def eval_general(model: str, out: str, limit: int | None) -> str:
    cmd = [sys.executable, "-m", "kai_decider.eval.general", "--print", PRINT, "--model", model,
           "--out", f"/results/{out}"]
    if limit:
        cmd += ["--limit", str(limit)]
    p = subprocess.run(cmd, cwd="/root/kai", capture_output=True, text=True)
    print(p.stderr[-4000:], file=sys.stderr)
    results.commit()
    hf_cache.commit()
    if p.returncode:
        raise RuntimeError(f"general eval failed ({p.returncode}): {p.stderr[-2000:]}")
    return p.stdout.strip().splitlines()[-1]


@app.function(image=hf_image, **KW)
def eval_external(model: str, seed: int, out: str, limit: int | None) -> str:
    cmd = [sys.executable, "-m", "kai_decider.eval.external", "--print", PRINT, "--model", model, "--seed", str(seed),
           "--out", f"/results/{out}"]
    if limit:
        cmd += ["--limit", str(limit)]
    p = subprocess.run(cmd, cwd="/root/kai", capture_output=True, text=True)
    print(p.stderr[-4000:], file=sys.stderr)
    results.commit()
    hf_cache.commit()
    if p.returncode:
        raise RuntimeError(f"external eval failed ({p.returncode}): {p.stderr[-2000:]}")
    return p.stdout.strip().splitlines()[-1]


FN = {"hf": eval_hf, "strands": eval_strands, "pplx": eval_pplx}

SO_BENCHES = ("typed-decisions", "opendecisions", "jevbench", "decisionpivot", "bev")


def _so(scorer: str, model: str, bench: str, seed: int, out: str, limit: int | None) -> str:
    cmd = [sys.executable, "-m", "kai_decider.eval.systemone", "--bench", bench, "--print", PRINT, "--scorer", scorer,
           "--model", model, "--seed", str(seed), "--out", f"/results/{out}"]
    if limit:
        cmd += ["--limit", str(limit)]
    train_vol.reload()
    p = subprocess.run(cmd, cwd="/root/kai", capture_output=True, text=True)
    print(p.stderr[-4000:], file=sys.stderr)
    results.commit()
    hf_cache.commit()
    if p.returncode:
        raise RuntimeError(f"{bench} failed ({p.returncode}): {p.stderr[-2000:]}")
    return p.stdout.strip().splitlines()[-1]


@app.function(image=hf_image, **KW)
def so_hf(model: str, bench: str, seed: int, out: str, limit: int | None) -> str:
    return _so("hf", model, bench, seed, out, limit)


@app.function(image=strands_image, **KW)
def so_strands(model: str, bench: str, seed: int, out: str, limit: int | None) -> str:
    return _so("strands", model, bench, seed, out, limit)


@app.function(image=pplx_image, **KW)
def so_pplx(model: str, bench: str, seed: int, out: str, limit: int | None) -> str:
    return _so("pplx", model, bench, seed, out, limit)


SO_FN = {"hf": so_hf, "strands": so_strands, "pplx": so_pplx}


@app.local_entrypoint()
def main(which: str = "glimmer-base", seed: int = 0, limit: int = 0, latency: int = 100, model: str = "",
         fit_t: bool = False, general: bool = False, external: bool = False, bench: str = ""):
    """--general runs the regression check (IFEval + MMLU), --external the Typed Decisions benchmark, --bench the
    public System One benchmarks (comma list or "all": typed-decisions, opendecisions, jevbench, decisionpivot, bev),
    instead of the decision eval; --limit caps IFEval prompts, Typed Decisions cases or benchmark items."""
    if which == "all-baselines":
        names = [k for k in MODELS]
    elif which == "custom":
        names = ["custom"]
    else:
        names = which.split(",")
    jobs = []
    for name in names:
        if name == "custom":  # a Hub id, or a merged print on the kai-train volume (/mnt/kai/merged/<run>)
            scorer, mid, img = "hf", model, "hf"
        else:
            scorer, mid, img = MODELS[name]
        label = Path(model).name if name == "custom" else name
        if bench:
            for b in (SO_BENCHES if bench == "all" else bench.split(",")):
                out = f"so-{b}-{label}-s{seed}{'-l' + str(limit) if limit else ''}.json"
                jobs.append((f"{name} {b}", SO_FN[img], (mid, b, seed, out, limit or None)))
            continue
        if external:
            if scorer != "hf":
                raise SystemExit(f"{name}: Typed Decisions runs through the hf scorer here; Strands posts its own")
            jobs.append((name, eval_external, (mid, seed, f"typed-decisions-{label}-s{seed}.json", limit or None)))
            continue
        if general:
            if scorer != "hf":
                raise SystemExit(f"{name}: the regression check runs on chat models only (hf scorer)")
            jobs.append((name, eval_general, (mid, f"general-{label}{'-l' + str(limit) if limit else ''}.json",
                                              limit or None)))
            continue
        out = f"{TAG}-{label}-s{seed}.json"
        jobs.append((name, FN[img], (mid, seed, limit or None, latency, out, fit_t)))
    for i in range(0, len(jobs), GPU_LIMIT):
        calls = [(name, fn.spawn(*args)) for name, fn, args in jobs[i:i + GPU_LIMIT]]
        for name, c in calls:
            try:
                print(name, c.get())
            except Exception as e:  # one failed baseline must not hide the others
                print(name, "FAILED", str(e)[:1500])
