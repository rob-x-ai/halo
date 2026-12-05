"""A print as the standard decision runtimes serve it, built and checked on Modal: the safetensors with their decision
files (transformers' decision pipeline), and GGUFs that llama.cpp's granite-switch reader and Ollama serve on
/v1/systemone.

    modal run modal_jobs/gguf_app.py --model meta-models/Muse-Glimmer-30B --name glimmer-base     # dry run, base
    modal run modal_jobs/gguf_app.py --model /mnt/kai/v1-soup/merged --name kai-decider-30b-glimmer \
        --temperatures '{"noul": 1.1, "choice": 1.0, "score": 1.05}'

Steps, with the tools the runtimes ship: decision_files writes decision.json, decision_template.jinja and the
systemone template beside the weights; llama.cpp's convert_hf_to_gguf.py converts (b12973, the llama.cpp Ollama
v0.40.21 bundles); gguf-py's copy_with_new_metadata adds the systemone template and the decision.* keys; llama-quantize
quantizes; `ollama create` imports the GGUF and `ollama show` must list the decision capability. Parity: the same
benchmark questions through Ollama's /v1/systemone and through `pipeline("decision")`, probabilities compared.
Everything lands in the `kai-gguf` volume under <name>/.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import modal

REPO = Path(__file__).resolve().parent.parent
LLAMA_CPP_TAG = "b12973"
OLLAMA_VERSION = "v0.40.21"
PRINT = "prints/kai-decider-30b-glimmer.yaml"
QUANTS = ("Q8_0", "Q4_K_M")

app = modal.App("kai-decider-gguf")
hf_cache = modal.Volume.from_name("kai-hf-cache", create_if_missing=True)
gguf_vol = modal.Volume.from_name("kai-gguf", create_if_missing=True)
results = modal.Volume.from_name("kai-results", create_if_missing=True)
train_vol = modal.Volume.from_name("kai-train", create_if_missing=True, version=2)
VOLS = {"/cache/hf": hf_cache, "/gguf": gguf_vol, "/results": results, "/mnt/kai": train_vol}
ENV = {"HF_HOME": "/cache/hf", "HF_XET_HIGH_PERFORMANCE": "1", "TOKENIZERS_PARALLELISM": "false",
       "PYTHONPATH": "/root/kai", "OLLAMA_MODELS": "/tmp/ollama-models"}

image = (
    modal.Image.from_registry("nvidia/cuda:12.8.1-devel-ubuntu24.04", add_python="3.12")
    .apt_install("git", "cmake", "build-essential", "curl", "zstd", "libgomp1")
    .run_commands(
        f"git clone --depth 1 --branch {LLAMA_CPP_TAG} https://github.com/ggml-org/llama.cpp /opt/llama.cpp",
        "cmake -S /opt/llama.cpp -B /opt/llama.cpp/build -DGGML_CUDA=ON -DLLAMA_CURL=OFF "
        "-DCMAKE_BUILD_TYPE=Release '-DCMAKE_CUDA_ARCHITECTURES=90;120' "
        "-DCMAKE_EXE_LINKER_FLAGS=-Wl,--allow-shlib-undefined",
        "cmake --build /opt/llama.cpp/build -j 32 --target llama-server llama-quantize",
        f"curl -fsSL https://github.com/ollama/ollama/releases/download/{OLLAMA_VERSION}/ollama-linux-amd64.tar.zst"
        " | zstd -d | tar -x -C /usr",
    )
    .pip_install("torch==2.10.0", index_url="https://download.pytorch.org/whl/cu128")
    .pip_install("transformers==5.26.0", "accelerate", "safetensors", "sentencepiece", "numpy", "pyyaml", "tqdm",
                 "datasets", "huggingface_hub", "protobuf")
    .run_commands("pip install -e /opt/llama.cpp/gguf-py")
    .env(ENV)
    .add_local_dir(REPO / "kai_decider", "/root/kai/kai_decider", ignore=["**/._*", "**/__pycache__"])
    .add_local_dir(REPO / "prints", "/root/kai/prints", ignore=["**/._*"])
)


def _sh(cmd: list[str], **kw) -> None:
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, **kw)


def _model_dir(model: str) -> Path:
    """A local path as is; a hub id at the print's pinned revision when it is the print's base."""
    if model.startswith("/"):
        return Path(model)
    from huggingface_hub import snapshot_download

    from kai_decider.prints import load_print

    pc = load_print(f"/root/kai/{PRINT}")
    return Path(snapshot_download(model, revision=pc.revision if model == pc.hub_id else None))


def _temperatures(model: str, temperatures: str) -> dict:
    """The per-type temperatures: given as JSON, else those the eval runner fitted beside a local print, else none."""
    if temperatures:
        return json.loads(temperatures)
    cfg = Path(model) / "decision_config.json"
    if model.startswith("/") and cfg.exists():
        temps = json.loads(cfg.read_text())["temperature"]
        print(f"temperatures from {cfg}: {temps}", flush=True)
        return temps
    return {}


def _workdir(model: str, name: str, temps: dict) -> Path:
    """The model's files with the print's decision files beside them: what the safetensors release ships."""
    from transformers import AutoTokenizer

    from kai_decider.decision_files import write_files
    from kai_decider.prints import load_print

    src, work = _model_dir(model), Path("/tmp/work") / name
    work.mkdir(parents=True, exist_ok=True)
    for f in src.iterdir():
        if f.name not in ("decision.json", "decision_template.jinja") and not (work / f.name).exists():
            (work / f.name).symlink_to(f.resolve())
    pc = load_print(f"/root/kai/{PRINT}")
    tok = AutoTokenizer.from_pretrained(pc.hub_id, revision=pc.revision)
    write_files(pc, tok, work, temps)
    return work


def _decorate(src: Path, dst: Path, systemone: str, temps: dict) -> None:
    """Copies a GGUF with the systemone template and the decision.* keys set (gguf-py's own copy); decision keys the
    print no longer sets are removed, so a decorated GGUF can be decorated again."""
    import gguf
    from gguf.scripts.gguf_new_metadata import MetadataDetails, copy_with_new_metadata

    from kai_decider.decision_files import gguf_metadata

    reader = gguf.GGUFReader(src, "r")
    arch = reader.get_field(gguf.Keys.General.ARCHITECTURE).contents()
    default = reader.get_field(gguf.Keys.Tokenizer.CHAT_TEMPLATE).contents()
    new = {gguf.Keys.Tokenizer.CHAT_TEMPLATE: MetadataDetails(gguf.GGUFValueType.STRING, [
        {"name": "default", "template": default}, {"name": "systemone", "template": systemone}])}
    for key, value in gguf_metadata(arch, temps).items():
        kind = gguf.GGUFValueType.STRING if isinstance(value, str) else gguf.GGUFValueType.FLOAT32
        new[key] = MetadataDetails(kind, value)
    stale = [k for k in reader.fields if k.startswith(f"{arch}.decision.") and k not in new]
    writer = gguf.GGUFWriter(dst, arch=arch, endianess=reader.endianess)
    copy_with_new_metadata(reader, writer, new, stale)


def _is_current(path: Path, systemone: str, temps: dict) -> bool:
    """The GGUF already carries this systemone template and exactly these decision.* keys."""
    import gguf

    from kai_decider.decision_files import gguf_metadata

    reader = gguf.GGUFReader(path, "r")
    arch = reader.get_field(gguf.Keys.General.ARCHITECTURE).contents()
    have = {k: reader.get_field(k).contents() for k in reader.fields if k.startswith(f"{arch}.decision.")}
    want = gguf_metadata(arch, temps)
    tmpl = reader.get_field(f"{gguf.Keys.Tokenizer.CHAT_TEMPLATE}.systemone")
    same = have.keys() == want.keys() and all(
        have[k] == v if isinstance(v, str) else abs(float(have[k]) - v) < 1e-6 for k, v in want.items())
    return same and tmpl is not None and tmpl.contents() == systemone


@app.function(image=image, gpu="H200", volumes=VOLS, timeout=6 * 3600, cpu=16, memory=262144, ephemeral_disk=524288)
def build(model: str, name: str, temperatures: str = "") -> dict:
    temps = _temperatures(model, temperatures)
    work = _workdir(model, name, temps)
    out = Path("/gguf") / name
    out.mkdir(parents=True, exist_ok=True)
    plain, bf16 = Path("/tmp") / f"{name}-plain-bf16.gguf", out / f"{name}-bf16.gguf"
    _sh([sys.executable, "/opt/llama.cpp/convert_hf_to_gguf.py", str(work), "--outtype", "bf16", "--outfile", str(plain)])
    _decorate(plain, bf16, (work / "systemone.jinja").read_text(), temps)
    plain.unlink()
    for q in QUANTS:
        _sh(["/opt/llama.cpp/build/bin/llama-quantize", str(bf16), str(out / f"{name}-{q}.gguf"), q])
    for f in ("decision.json", "decision_template.jinja", "systemone.jinja"):
        (out / f).write_text((work / f).read_text())
    gguf_vol.commit()
    return {"files": sorted(p.name for p in out.iterdir())}


@app.function(image=image, volumes=VOLS, timeout=6 * 3600, cpu=8, memory=65536, ephemeral_disk=524288)
def redecorate(name: str, temperatures: str = "", quants: str = "bf16,Q8_0,Q4_K_M") -> dict:
    """Rewrites the decision files and the GGUFs' decision metadata of /gguf/<name>/ from the current print code. A
    GGUF is replaced by a rename once its new copy is whole, so a preempted run leaves every file usable, and a file
    already current is skipped."""
    from transformers import AutoTokenizer

    from kai_decider.decision_files import write_files
    from kai_decider.prints import load_print

    temps = json.loads(temperatures) if temperatures else {}
    out = Path("/gguf") / name
    pc = load_print(f"/root/kai/{PRINT}")
    write_files(pc, AutoTokenizer.from_pretrained(pc.hub_id, revision=pc.revision), out, temps)
    systemone = (out / "systemone.jinja").read_text()
    for q in quants.split(","):
        src, tmp, part = out / f"{name}-{q}.gguf", Path("/tmp") / f"{name}-{q}.gguf", out / f"{name}-{q}.gguf.part"
        if _is_current(src, systemone, temps):
            print(f"{src.name}: current", flush=True)
            continue
        _decorate(src, tmp, systemone, temps)
        _sh(["cp", str(tmp), str(part)])
        os.replace(part, src)
        tmp.unlink()
        gguf_vol.commit()
    return {"files": sorted(p.name for p in out.iterdir())}


def _ollama(name: str, gguf: Path) -> str:
    """Serves the GGUF with Ollama; returns `ollama show`, which must list the decision capability."""
    subprocess.Popen(["ollama", "serve"], stdout=open("/tmp/ollama.log", "w"), stderr=subprocess.STDOUT)
    for _ in range(60):
        if subprocess.run(["ollama", "list"], capture_output=True).returncode == 0:
            break
        time.sleep(1)
    Path("/tmp/Modelfile").write_text(f"FROM {gguf}\n")
    _sh(["ollama", "create", name, "-f", "/tmp/Modelfile"])
    show = subprocess.run(["ollama", "show", name], capture_output=True, text=True, check=True).stdout
    print(show, flush=True)
    return show


def _bench(scorer: str, model: str, bench: str, limit: int, out: str, url: str = "") -> dict:
    cmd = [sys.executable, "-m", "kai_decider.eval.systemone", "--bench", bench, "--print", PRINT, "--model", model,
           "--scorer", scorer, "--limit", str(limit), "--out", out]
    if url:
        cmd += ["--url", url]
    _sh(cmd, cwd="/root/kai")
    return json.loads(Path(out).read_text())


@app.function(image=image, gpu="H200", volumes=VOLS, timeout=6 * 3600, cpu=16, memory=262144, ephemeral_disk=524288)
def parity(model: str, name: str, quant: str = "Q8_0", limit: int = 40, temperatures: str = "") -> dict:
    import numpy as np

    temps = _temperatures(model, temperatures)
    gguf = Path("/gguf") / name / f"{name}-{quant}.gguf"
    show = _ollama(name, gguf)
    report: dict = {"ollama_show_lists_decision": "decision" in show.lower(), "gguf": str(gguf), "benches": {}}
    runs = {}
    for bench in ("typed-decisions", "opendecisions", "jevbench"):
        runs[bench] = {"ollama": _bench("http", name, bench, limit, f"/tmp/{bench}-ollama.json",
                                        "http://127.0.0.1:11434/v1/systemone")}
    subprocess.run(["pkill", "-f", "ollama"], check=False)
    time.sleep(5)
    work = _workdir(model, name, temps)
    for bench in runs:
        runs[bench]["pipeline"] = _bench("pipeline", str(work), bench, limit, f"/tmp/{bench}-pipeline.json")
        a, b = runs[bench]["ollama"]["items"], runs[bench]["pipeline"]["items"]
        diff = [float(np.max(np.abs(np.array(x["probs"]) - np.array(y["probs"])))) for x, y in zip(a, b)]
        agree = [int(np.argmax(x["probs"]) == np.argmax(y["probs"])) for x, y in zip(a, b)]
        report["benches"][bench] = {"n": len(diff), "max_abs_diff": max(diff), "mean_abs_diff": float(np.mean(diff)),
                                    "argmax_agreement": float(np.mean(agree)),
                                    "accuracy_ollama": runs[bench]["ollama"]["overall"]["accuracy"],
                                    "accuracy_pipeline": runs[bench]["pipeline"]["overall"]["accuracy"]}
    Path(f"/results/parity-{name}-{quant}.json").write_text(json.dumps(report, indent=1))
    results.commit()
    print(json.dumps(report, indent=1), flush=True)
    return report


@app.function(image=image, gpu="H200", volumes=VOLS, timeout=12 * 3600, cpu=16, memory=262144, ephemeral_disk=524288)
def bench_ollama(model: str, label: str, benches: str = "typed-decisions,opendecisions,jevbench,decisionpivot,bev",
                 limit: int = 0, seed: int = 0) -> dict:
    """The public System One benchmarks through Ollama's /v1/systemone: `model` is an Ollama library tag (pulled, e.g.
    clef) or a GGUF in the kai-gguf volume (imported). Results as /results/so-<bench>-<label>-s<seed>.json."""
    subprocess.Popen(["ollama", "serve"], stdout=open("/tmp/ollama.log", "w"), stderr=subprocess.STDOUT)
    for _ in range(60):
        if subprocess.run(["ollama", "list"], capture_output=True).returncode == 0:
            break
        time.sleep(1)
    if model.startswith("/gguf/"):
        _ollama_create = Path("/tmp/Modelfile")
        _ollama_create.write_text(f"FROM {model}\n")
        _sh(["ollama", "create", label, "-f", str(_ollama_create)])
        tag = label
    else:
        _sh(["ollama", "pull", model])
        tag = model
    show = subprocess.run(["ollama", "show", tag], capture_output=True, text=True, check=True).stdout
    print(show, flush=True)
    heads = {}
    for bench in benches.split(","):
        out = f"/results/so-{bench}-{label}-s{seed}{f'-l{limit}' if limit else ''}.json"
        cmd = [sys.executable, "-m", "kai_decider.eval.systemone", "--bench", bench, "--print", PRINT, "--model", tag,
               "--scorer", "http", "--url", "http://127.0.0.1:11434/v1/systemone", "--seed", str(seed), "--out", out]
        if limit:
            cmd += ["--limit", str(limit)]
        p = subprocess.run(cmd, cwd="/root/kai", capture_output=True, text=True)
        print(p.stdout[-2000:], p.stderr[-3000:], flush=True)
        results.commit()
        heads[bench] = json.loads(Path(out).read_text())["headline"] if p.returncode == 0 else f"failed: {p.returncode}"
    return {"model": model, "label": label, "show": show, "headline": heads}


def _wait_http(url: str, seconds: int = 900) -> None:
    import urllib.request

    for _ in range(seconds):
        try:
            urllib.request.urlopen(url, timeout=2)
            return
        except Exception:
            time.sleep(1)
    raise TimeoutError(f"{url} did not answer in {seconds} s")


@app.function(image=image, gpu="RTX-PRO-6000", volumes=VOLS, timeout=6 * 3600, cpu=8, memory=131072, ephemeral_disk=524288)
def latency(name: str, quant: str = "Q4_K_M", requests: str = "/results/di/latency-sample.jsonl", server: str = "ollama",
            ctx: int = 65536, parallel: int = 16, ubatch: int = 2048) -> dict:
    """Wall time of each request of `requests` ({"state", "questions"} per line), one at a time against /v1/systemone,
    as the Decision Index maintainers measure it (one RTX PRO 6000, one process). server: ollama or llama-server.
    `parallel` slots let llama.cpp evaluate the shared prompt prefix of a request's questions once (one unified KV
    pool of `ctx` tokens)."""
    import urllib.request

    import numpy as np

    gguf = Path("/gguf") / name / f"{name}-{quant}.gguf"
    if server == "ollama":
        os.environ["OLLAMA_CONTEXT_LENGTH"] = str(ctx)  # the board forbids truncation: the context holds any request
        os.environ["OLLAMA_NUM_PARALLEL"] = str(parallel)
        _ollama(name, gguf)
        url, model = "http://127.0.0.1:11434/v1/systemone", name
    else:
        subprocess.Popen(["/opt/llama.cpp/build/bin/llama-server", "-m", str(gguf), "-ngl", "999", "-c", str(ctx),
                          "--port", "8080", "-fa", "on", "-np", str(parallel), "-kvu", "-ub", str(ubatch),
                          "-b", str(max(ubatch, 2048))], stdout=open("/tmp/llama.log", "w"), stderr=subprocess.STDOUT)
        _wait_http("http://127.0.0.1:8080/health")
        url, model = "http://127.0.0.1:8080/v1/systemone", name
    reqs = [json.loads(x) for x in Path(requests).read_text().splitlines() if x.strip()]
    times, errors, tokens, rows = [], 0, [], []
    for i, r in enumerate([reqs[0]] + reqs):  # the first request loads the model and is not timed
        body = json.dumps({"model": model, "state": r["state"], "questions": r["questions"]}).encode()
        t0 = time.perf_counter()
        try:
            resp = json.loads(urllib.request.urlopen(urllib.request.Request(url, body, {"Content-Type": "application/json"}),
                                                     timeout=600).read())
        except Exception as e:  # an error is a request the board counts unanswered: recorded, not timed
            errors += i > 0
            print("error", r.get("benchmark"), str(e)[:300], flush=True)
            continue
        dt = (time.perf_counter() - t0) * 1000
        if i == 0:
            continue
        times.append(dt)
        tokens.append((resp.get("usage") or {}).get("input_tokens", 0))
        rows.append({"benchmark": r.get("benchmark"), "questions": len(r["questions"]), "ms": dt, "tokens": tokens[-1]})
    t = np.array(times)
    by_bench: dict = {}
    for x in rows:
        by_bench.setdefault(x["benchmark"], []).append(x["ms"])
    report = {"gguf": str(gguf), "server": server, "gpu": "RTX-PRO-6000", "ctx": ctx, "parallel": parallel,
              "ubatch": ubatch, "n": len(t), "errors": errors,
              "median_ms": float(np.median(t)), "mean_ms": float(t.mean()), "p80_ms": float(np.percentile(t, 80)),
              "p95_ms": float(np.percentile(t, 95)), "max_ms": float(t.max()),
              "input_tokens_mean": float(np.mean(tokens)), "by_benchmark_median_ms":
              {b: round(float(np.median(v)), 1) for b, v in sorted(by_bench.items())}}
    out = Path(f"/results/latency-{name}-{quant}-{server}-np{parallel}.json")
    out.write_text(json.dumps({**report, "rows": rows}, indent=1))
    results.commit()
    print(json.dumps(report, indent=1), flush=True)
    return report


@app.local_entrypoint()
def main(model: str = "meta-models/Muse-Glimmer-30B", name: str = "glimmer-base", temperatures: str = "",
         skip_build: bool = False, quant: str = "Q8_0", limit: int = 40) -> None:
    if not skip_build:
        print(build.remote(model, name, temperatures))
    print(json.dumps(parity.remote(model, name, quant, limit, temperatures), indent=1))
