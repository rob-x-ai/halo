"""Trains a print on Modal with Halo, from the competition-branch checkout (Muse support is not in the 1.3.0 image's Halo).

    # export the locked train split for the print first:
    python -m kai_decider.data.export --data ../../data/v1 --print prints/kai-decider-30b-glimmer.yaml --out ../../data/export/v1-glimmer
    KAI_EXPORT=../../data/export/v1-glimmer modal run --detach modal_jobs/train_app.py::train --run v1-s0
    modal run --detach modal_jobs/train_app.py::smoke                      # 20 steps on one GPU, to check the stack
    modal run --detach modal_jobs/train_app.py::merge --run v1-s0          # adapter -> standalone checkpoint on the volume

The Halo checkout is mounted (not copied into the image) at /halo with PYTHONPATH pointing at it, so the image's own
/workspace copy of Halo 1.3.0 is never imported. Checkpoints, merged models and the HF cache live on the `kai-train`
volume (v2); the eval app mounts the same volume to score a merged model.
"""

from __future__ import annotations

import os
import subprocess
import threading
import time
from pathlib import Path

import modal

REPO = Path(__file__).resolve().parent.parent
HALO = Path(os.environ.get("KAI_HALO", REPO.parent))  # the private copy this folder sits in
DATA_ROOT = Path(os.environ.get("KAI_DATA_ROOT", REPO.parent.parent / "data"))
EXPORT = Path(os.environ.get("KAI_EXPORT", DATA_ROOT / "export" / "v1-glimmer"))
CONFIG = os.environ.get("KAI_TRAIN_CONFIG", "configs/halo/sft-kai-decider-30b-glimmer.yaml")
IMAGE = os.environ.get("KAI_HALO_IMAGE", "public.ecr.aws/whitecircle/halo:blackwell-1.3.0")
GPUS = int(os.environ.get("KAI_GPUS", "8"))
GPU_LIMIT = int(os.environ.get("KAI_GPU_LIMIT", "10"))  # the Modal workspace's concurrent GPU limit

app = modal.App("kai-decider-train")
vol = modal.Volume.from_name("kai-train", create_if_missing=True, version=2)
IGNORE = ["**/._*", "**/__pycache__", "**/.DS_Store"]

image = (
    modal.Image.from_registry(IMAGE)
    .entrypoint([])
    .run_commands("pip install --upgrade 'typing_extensions>=4.14' 'aiohttp>=3.12'")
    .env({
        "PYTHONPATH": "/halo",
        "CUDA_DEVICE_MAX_CONNECTIONS": "1",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "HF_HOME": "/mnt/kai/hf",
        "HF_DATASETS_CACHE": "/mnt/kai/hf/datasets",
        "HF_XET_HIGH_PERFORMANCE": "1",
        "TMPDIR": "/mnt/kai/tmp",
        "HALO_DATA_ROOT": "/mnt/kai",
        "HALO_IN_CONTAINER": "1",
    })
)
for sub in ("halo", "scripts", "jinja-templates", "examples", "launcher-configs"):
    image = image.add_local_dir(HALO / sub, f"/halo/{sub}", ignore=IGNORE)
image = image.add_local_dir(REPO / "configs", "/kai/configs", ignore=IGNORE)
if EXPORT.exists():
    image = image.add_local_dir(EXPORT, "/data/export", ignore=IGNORE)


def _prep() -> None:
    for d in ("hf/datasets", "tmp", "checkpoints", "merged", "logs"):
        Path("/mnt/kai", d).mkdir(parents=True, exist_ok=True)


def _committer(stop: threading.Event, every: int = 900) -> threading.Thread:
    def loop() -> None:
        while not stop.wait(every):
            try:
                vol.commit()
            except Exception as e:  # a failed periodic commit must not kill the run
                print("periodic commit failed:", e)
    t = threading.Thread(target=loop, daemon=True)
    t.start()
    return t


def _launch(cmd: list[str], log: str) -> int:
    _prep()
    stop = threading.Event()
    _committer(stop)
    print("launch:", " ".join(cmd), flush=True)
    t0 = time.time()
    with open(f"/mnt/kai/logs/{log}", "w") as f:
        p = subprocess.Popen(cmd, cwd="/halo", stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in p.stdout:  # type: ignore[union-attr]
            print(line, end="", flush=True)
            f.write(line)
        rc = p.wait()
    stop.set()
    print(f"exit {rc} after {(time.time() - t0) / 60:.1f} min", flush=True)
    vol.commit()
    return rc


@app.function(image=image, gpu=f"B200:{GPUS}", volumes={"/mnt/kai": vol}, timeout=12 * 3600)
def train(run: str, extra: str = "", export_sub: str = "") -> int:
    """`extra` is space-separated CLI overrides, e.g. "--seed=1 --learning_rate=5e-5". `export_sub` trains on
    /data/export/<export_sub>/train.jsonl (a per-seed export: its own option orders and soft-label draws)."""
    out = f"/mnt/kai/checkpoints/{run}"
    cfg = f"/kai/{CONFIG}"
    if export_sub:
        text = Path(cfg).read_text()
        if "/data/export/train.jsonl" not in text:
            raise SystemExit("config does not name /data/export/train.jsonl")
        cfg = f"/tmp/{Path(CONFIG).stem}-{export_sub}.yaml"
        Path(cfg).write_text(text.replace("/data/export/train.jsonl", f"/data/export/{export_sub}/train.jsonl"))
    cmd = ["torchrun", f"--nproc_per_node={GPUS}", "scripts/training/sft.py", cfg,
           f"--output_dir={out}", *extra.split()]
    return _launch(cmd, f"train-{run}.log")


@app.function(image=image, gpu="B200", volumes={"/mnt/kai": vol}, timeout=2 * 3600)
def smoke_one(run: str, steps: int) -> int:
    cmd = ["torchrun", "--nproc_per_node=1", "scripts/training/sft.py", f"/kai/{CONFIG}",
           f"--output_dir=/mnt/kai/checkpoints/{run}", f"--max_steps={steps}", "--save_strategy=no",
           "--eval_strategy=no"]
    return _launch(cmd, f"smoke-{run}.log")


@app.function(image=image, cpu=16, memory=196608, volumes={"/mnt/kai": vol}, timeout=3 * 3600)
def merge_one(run: str, checkpoint: str = "") -> str:
    """Folds the run's adapter (its final save, or checkpoint-N) into the base, at the revision the adapter records."""
    vol.reload()
    root = Path(f"/mnt/kai/checkpoints/{run}")
    src = root / checkpoint if checkpoint else root
    if not (src / "adapter_config.json").exists():
        saves = sorted(root.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[1]))
        if not saves:
            raise SystemExit(f"no adapter under {root}")
        src = saves[-1]
    out = f"/mnt/kai/merged/{run}"
    rc = _launch(["python", "scripts/after_training/merge_peft_adapters.py", f"--adapter_dir={src}",
                  f"--output_dir={out}"], f"merge-{run}.log")
    if rc:
        raise SystemExit(f"merge failed ({rc})")
    return out


@app.function(image=image, cpu=16, memory=65536, volumes={"/mnt/kai": vol}, timeout=3 * 3600)
def soup_one(runs: list[str], out: str) -> str:
    """The equal-weight average of merged runs (a seed soup), as one checkpoint on the volume."""
    vol.reload()
    dst = f"/mnt/kai/merged/{out}"
    rc = _launch(["python", "scripts/after_training/merge_models.py", "--method=linear", f"--output_dir={dst}",
                  "--models", *[f"/mnt/kai/merged/{r}" for r in runs]], f"soup-{out}.log")
    if rc:
        raise SystemExit(f"soup failed ({rc})")
    return dst


@app.local_entrypoint()
def seeds(prefix: str, seeds: str = "0,1,2", extra: str = "") -> None:
    """Trains one run per seed, as many at once as GPU_LIMIT holds (one at a time on 10 GPUs), then merges each
    adapter: <prefix>-s<seed> on the volume."""
    runs = {int(x): f"{prefix}-s{x}" for x in seeds.split(",")}
    at_once = max(1, GPU_LIMIT // GPUS)
    failed = []
    keys = list(runs)
    for i in range(0, len(keys), at_once):
        # a per-seed export (EXPORT/s<seed>/train.jsonl) when there is one, else the shared export
        calls = {k: train.spawn(runs[k], f"--seed={k} {extra}".strip(),
                                f"s{k}" if (EXPORT / f"s{k}" / "train.jsonl").exists() else "")
                 for k in keys[i:i + at_once]}
        failed += [runs[k] for k, c in calls.items() if c.get() != 0]
    if failed:
        raise SystemExit(f"training failed: {failed}")
    for r, out in zip(runs.values(), merge_one.map(list(runs.values()))):
        print(r, "->", out)


@app.local_entrypoint()
def soup(runs: str, out: str) -> None:
    print(soup_one.remote(runs.split(","), out))


@app.local_entrypoint()
def smoke(run: str = "smoke", steps: int = 20) -> None:
    raise SystemExit(smoke_one.remote(run, steps))


@app.local_entrypoint()
def merge(run: str, checkpoint: str = "") -> None:
    print(merge_one.remote(run, checkpoint))
