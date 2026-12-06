"""Trains a print on Modal with Halo, from the competition-branch checkout (Muse support is not in the 1.3.0 image's Halo).

    # the config reads the print's export from the dataset repo (kroonen-ai/kai-decider-data:export-<print>@train),
    # the file `python -m kai_decider.data.export --data ../../data/v1 --print <print> --out <dir>` writes
    KAI_TRAIN_CONFIG=configs/halo/sft-kai-decider-30b-glimmer.yaml modal run --detach modal_jobs/train_app.py::train --run v1-s0
    modal run --detach modal_jobs/train_app.py::smoke                      # 20 steps on one GPU, to check the stack
    modal run --detach modal_jobs/train_app.py::merge --run v1             # adapter -> standalone checkpoint on the volume

The Halo checkout is mounted (not copied into the image) at /halo with PYTHONPATH pointing at it, so the image's own
/workspace copy of Halo 1.3.0 is never imported. Checkpoints, merged models and the HF cache live on the `kai-train`
volume (a version-2 Modal volume); the eval app mounts the same volume to score a merged model.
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
        "KAI_TRAIN_CONFIG": CONFIG,  # the container reads CONFIG again on import: it must see the launcher's choice
    })
)
for sub in ("halo", "scripts", "jinja-templates", "examples", "launcher-configs"):
    image = image.add_local_dir(HALO / sub, f"/halo/{sub}", ignore=IGNORE)
image = image.add_local_dir(REPO / "configs", "/kai/configs", ignore=IGNORE)
image = image.add_local_dir(REPO / "configs", "/halo/kai-decider/configs", ignore=IGNORE)  # the paths configs name
if EXPORT.exists():  # a local export, for a config that names /data/export/train.jsonl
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
def train(run: str, extra: str = "") -> int:
    """Trains the config on the print's export (its `dataset:` entry). `extra` is space-separated CLI overrides,
    e.g. "--learning_rate=5e-5"."""
    cmd = ["torchrun", f"--nproc_per_node={GPUS}", "scripts/training/sft.py", f"/kai/{CONFIG}",
           f"--output_dir=/mnt/kai/checkpoints/{run}", *extra.split()]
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


@app.function(image=image, cpu=8, memory=32768, volumes={"/mnt/kai": vol}, timeout=3 * 3600,
              secrets=[modal.Secret.from_local_environ(["HF_TOKEN"])] if "HF_TOKEN" in os.environ else [])  # push: launch with HF_TOKEN
def push_one(run: str, repo: str) -> str:
    """Uploads the merged print to a private Hub model repo, for evals and the release to read."""
    from huggingface_hub import HfApi

    vol.reload()
    api = HfApi()
    api.create_repo(repo, private=True, exist_ok=True)
    api.upload_folder(repo_id=repo, folder_path=f"/mnt/kai/merged/{run}", commit_message=f"merged {run}")
    return repo


@app.local_entrypoint()
def smoke(run: str = "smoke", steps: int = 20) -> None:
    raise SystemExit(smoke_one.remote(run, steps))


@app.local_entrypoint()
def merge(run: str, checkpoint: str = "") -> None:
    print(merge_one.remote(run, checkpoint))


@app.local_entrypoint()
def push(run: str, repo: str) -> None:
    print(push_one.remote(run, repo))
