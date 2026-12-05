"""A print as the standard decision runtimes serve it, built and checked on Modal: the safetensors with their decision
files (transformers' decision pipeline), and GGUFs that llama.cpp's openjev reader and Ollama serve on /v1/systemone.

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
        "-DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=90 "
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


def _workdir(model: str, name: str, temps: dict) -> Path:
    """The model's files with the print's decision files beside them: what the safetensors release ships."""
    from transformers import AutoTokenizer

    from kai_decider.decision_files import decision_config, template
    from kai_decider.prints import load_print

    src, work = _model_dir(model), Path("/tmp/work") / name
    work.mkdir(parents=True, exist_ok=True)
    for f in src.iterdir():
        if f.name not in ("decision.json", "decision_template.jinja") and not (work / f.name).exists():
            (work / f.name).symlink_to(f.resolve())
    pc = load_print(f"/root/kai/{PRINT}")
    tok = AutoTokenizer.from_pretrained(pc.hub_id, revision=pc.revision)
    (work / "decision.json").write_text(json.dumps(decision_config(temps), indent=2) + "\n")
    (work / "decision_template.jinja").write_text(template(pc, tok, "transformers"))
    (work / "systemone.jinja").write_text(template(pc, tok, "llama.cpp"))
    return work


def _decorate(src: Path, dst: Path, systemone: str, temps: dict) -> None:
    """Copies a GGUF with the systemone template and the decision.* keys added (gguf-py's own copy)."""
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
    writer = gguf.GGUFWriter(dst, arch=arch, endianess=reader.endianess)
    copy_with_new_metadata(reader, writer, new, [])


@app.function(image=image, gpu="H200", volumes=VOLS, timeout=6 * 3600, cpu=16, memory=262144, ephemeral_disk=524288)
def build(model: str, name: str, temperatures: str = "") -> dict:
    temps = json.loads(temperatures) if temperatures else {}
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

    temps = json.loads(temperatures) if temperatures else {}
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


@app.local_entrypoint()
def main(model: str = "meta-models/Muse-Glimmer-30B", name: str = "glimmer-base", temperatures: str = "",
         skip_build: bool = False, quant: str = "Q8_0", limit: int = 40) -> None:
    if not skip_build:
        print(build.remote(model, name, temperatures))
    print(json.dumps(parity.remote(model, name, quant, limit, temperatures), indent=1))
