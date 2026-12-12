"""Train a LoRA on the gold mix with Halo on Modal, one B200.

    uvx modal run train/sft_modal.py --run R --stage fetch             the run's base model to the Volume, no GPU
    uvx modal run train/sft_modal.py --run R --stage upload --data F   the mix goes to the Volume, no GPU
                                                                       (F.gz: sent compressed, unpacked by the run)
    uvx modal run train/sft_modal.py --run R --stage check             3 steps, capped at 12 minutes
    uvx modal run train/sft_modal.py --run R --stage train             the run, capped at 4 hours
    uvx modal run train/sft_modal.py --run R --stage merge [--step N]  an adapter folded into the base, no GPU
    uvx modal run train/predict_modal.py --model-dir /mnt/halo/merged/R --eval ... --out ...

Restored on 2026-12-08 for a new Modal account (the first was closed on
2026-12-07 with its Volume): the Volume is created when missing, fetch takes
the revisions the first runs used, and eg2-m1 is M1's run. train/runs.py and
train/hf.py keep the same runs for Hugging Face Jobs. The training files are
built by train/build_data.py:

    python3 -m train.build_data stage-a --mix out/mix/gold-v1 --out A.jsonl && gzip -k A.jsonl
    uvx modal run train/sft_modal.py --run e2b-stage-a --stage upload --data A.jsonl.gz
    uvx modal run train/sft_modal.py --run e2b-stage-a --stage fetch
    uvx modal run train/sft_modal.py --run e2b-stage-a --stage strip-audio

RUNS keeps every run's settings, so an old run can be read back:

  gold-v1-r64     attention only (q/k/v/o), r 64, one epoch, lr 1e-4, the
                  110,702-row mix. Learned titles, codes and the hierarchy;
                  stored no requirement list, not even on its own training
                  prompts (train/recall_set.py --trained).
  gold-v1b-mlp-e3 the same plus the dense MLP of every layer (mlp.gate_proj,
                  mlp.up_proj, mlp.down_proj: named by path, because Halo
                  peels bare gate/up/down_proj off to the routed experts),
                  three epochs, lr 2e-4, the 116,331-row mix with the O*NET
                  requirement tasks; a save at the end of each epoch, so the
                  memory check can be run on epochs 1, 2 and 3. The routed
                  experts take no adapter: at r 64 they would hold about 1.9
                  billion parameters, and their merge is untested here.

'check' is the train run itself, cut at 3 steps and saved nowhere that 'train'
reads: look at the first loss (the stock template's is near 7, the patched one
must be far lower), the peak GPU memory and that no row was dropped, before
paying for 'train'.

The mix is public ESCO and O*NET data (NOTICE). The rows render under
train/template.py, which tests/test_template.py holds to the scoring prompt.
No token, no logging service, no retries. Adapter saves every 250 steps reach
the Volume's background commits, so a run cut off leaves its last one; a save
holds no optimizer state, so a cut run is not resumed.
"""
import hashlib
import sys
from pathlib import Path

import modal

MNT = "/mnt/halo"
MODEL_DIR = f"{MNT}/models/gemma-4-26b-a4b-it"
# Other base models: Hugging Face id and the folder fetch() fills on the Volume.
MODELS = {
    "gemma-4-26b-a4b-it": "google/gemma-4-26B-A4B-it",
    "gemma-4-e2b-it": "google/gemma-4-E2B-it",
    "embeddinggemma-2": "google/embeddinggemma-2",
}
# The revisions the first E2B and EmbeddingGemma 2 runs used (train/runs.py); fetch
# takes these, else the current one.
REVISIONS = {
    "gemma-4-e2b-it": "4adf15748de9e1a0097b6274cee9c15836c41c37",
    "embeddinggemma-2": "f9972ac22e696a105c482202646979e33e4b5a1e",
}
# Derived on the Volume by strip_audio(): E2B without its audio tower, whose
# attention has no sdpa path in transformers 5.24 (the training data is text).
TEXT_ONLY = {"gemma-4-e2b-it-noaudio": "gemma-4-e2b-it"}
ATTENTION = ["q_proj", "k_proj", "v_proj", "o_proj"]
DENSE_MLP = ["mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"]
RUNS = {
    "gold-v1-r64": dict(
        data="gold-v1", config=dict(lora_target_modules=ATTENTION)
    ),
    "gold-v1b-mlp-e3": dict(
        data="gold-v1b",
        config=dict(
            lora_target_modules=ATTENTION + DENSE_MLP,
            learning_rate=2e-4,
            num_train_epochs=3.0,
            save_strategy="epoch",
        ),
    ),
    # Gemma 4 E2B, the phone's model: does Halo train it at all?
    # M1, the retriever: does Halo's embedding trainer load EmbeddingGemma 2?
    "eg2-check": dict(
        data="eg2-check",
        file="pairs.jsonl",
        model="embeddinggemma-2",
        method="embedding",
        config=dict(
            loss_type="mnrl",
            pooling_mode="mean",
            matryoshka_dimensions=[768, 512, 256, 128],
            max_length=64,
            per_device_train_batch_size=64,
            learning_rate=2e-5,
            attn_implementation="eager",
            bf16=True,
            logging_steps=1,
            report_to="none",
            seed=0,
        ),
    ),
    # M1: EmbeddingGemma 2 on the retrieval triplets (m1/halo_data.py), as train/runs.py.
    "eg2-m1": dict(
        data="m1-v1",
        file="train.triplets.jsonl",
        model="embeddinggemma-2",
        method="embedding",
        config=dict(
            loss_type="mnrl",
            pooling_mode="mean",
            matryoshka_dimensions=[768, 512, 256, 128],
            max_length=64,
            per_device_train_batch_size=64,
            learning_rate=2e-5,
            num_train_epochs=1.0,
            attn_implementation="eager",
            bf16=True,
            logging_steps=10,
            save_strategy="epoch",
            report_to="none",
            seed=0,
        ),
    ),
    # M3 Stage B: decision rows in LiteRT-LM's Decision API layout (cofferdam-training
    # f744d35), 80,772 rows, plus 10,000 Stage A rows replayed; a new LoRA on the
    # merged Stage A model.
    "e2b-stage-b": dict(
        data="stage-b-v1",
        model="merged/e2b-stage-a",
        config=dict(
            lora_target_modules=ATTENTION + DENSE_MLP,
            learning_rate=1e-4,
            lora_dropout=0.05,
            save_steps=400,
        ),
    ),
    # M3 Stage A: E2B on the gold mix, the requirement tasks seen twice. Three
    # times was the plan; twice fits the starter credit left on 2026-12-02.
    "e2b-stage-a": dict(
        data="gold-v1b-a",
        repeat_from="gold-v1b",
        model="gemma-4-e2b-it-noaudio",
        config=dict(
            lora_target_modules=ATTENTION + DENSE_MLP,
            learning_rate=1e-4,
            lora_dropout=0.05,
            save_steps=600,
        ),
    ),
    "e2b-noaudio-check": dict(
        data="gold-v1b",
        model="gemma-4-e2b-it-noaudio",
        config=dict(lora_target_modules=ATTENTION + DENSE_MLP, learning_rate=2e-4),
    ),
    "e2b-check": dict(
        data="gold-v1b",
        model="gemma-4-e2b-it",
        # Its audio tower has no sdpa path in transformers 5.24.
        config=dict(
            lora_target_modules=ATTENTION + DENSE_MLP, learning_rate=2e-4, attn_implementation="eager"
        ),
    ),
}


def model_dir(run):
    """A name under models/, or a path under the Volume such as merged/<run>."""
    name = RUNS[run].get("model", "gemma-4-26b-a4b-it")
    return f"{MNT}/{name}" if "/" in name else f"{MNT}/models/{name}"


def paths(run):
    if run not in RUNS:
        raise SystemExit(f"--run is one of {sorted(RUNS)}")
    return dict(
        data=f"{MNT}/data/{RUNS[run]['data']}/{RUNS[run].get('file', 'train.messages.jsonl')}",
        out=f"{MNT}/checkpoints/{run}",
        check=f"{MNT}/checkpoints/{run}-check",
        merged=f"{MNT}/merged/{run}",
    )


TEMPLATE = f"{MNT}/data/train_template.jinja"

app = modal.App("halo-sft")
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)

image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:blackwell-1.3.1")
    .entrypoint([])
    .run_commands(
        "pip install --upgrade 'typing_extensions>=4.14' 'aiohttp>=3.12' 'whitehalo==1.3.1'"
    )
    .env(
        {
            "PYTHONPATH": "/workspace",
            "HALO_IN_CONTAINER": "1",
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "HF_HOME": f"{MNT}/hf",
            "HF_DATASETS_CACHE": f"{MNT}/hf/datasets",
            "TMPDIR": f"{MNT}/tmp",
            "HALO_DATA_ROOT": MNT,
            # Halo otherwise takes the largest mount as scratch, which on the new
            # account (2026-12-08) is Modal's read-only /__modal/.debug_shell.
            "HALO_SCRATCH": MNT,
        }
    )
    .add_local_file(Path(__file__).with_name("template.py"), "/opt/cofferdam/template.py")
)

# One optimizer step is 4 packed rows of 4,096 tokens.
CONFIG = dict(
    conversation_field="messages",
    train_on_completions_only=True,
    chat_template=TEMPLATE,
    force_chat_template=True,
    pad_token="<pad>",
    moe_balancing="none",
    attn_implementation="sdpa",
    packing=True,
    packing_strategy="bfd",
    max_length=4096,
    use_peft=True,
    lora_r=64,
    lora_alpha=64,
    lora_target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    learning_rate=1e-4,
    lr_scheduler_type="cosine",
    warmup_steps=32,
    num_train_epochs=1.0,
    per_device_train_batch_size=1,
    gradient_accumulation_steps=4,
    logging_steps=5,
    logging_first_step=True,
    eval_strategy="no",
    save_strategy="steps",
    save_steps=250,
    save_only_model=True,
    remove_unused_columns=False,
    dataloader_num_workers=2,
    seed=0,
    report_to="none",
)


def _run(run, out_dir, **changes):
    import os
    import subprocess
    import threading
    import tempfile
    import time

    # The container runtime can point TMPDIR at a read-only folder (seen 2026-12-02
    # and 2026-12-08): set it before whitehalo is imported, which keeps the path.
    Path(MNT, "tmp").mkdir(parents=True, exist_ok=True)
    os.environ["TMPDIR"] = tempfile.tempdir = f"{MNT}/tmp"
    import whitehalo as wh

    sys.path.insert(0, "/opt/cofferdam")
    from template import prepare

    DATA = paths(run)["data"]
    MODEL_DIR = model_dir(run)
    if not Path(DATA).exists() and Path(DATA + ".gz").exists():  # uploaded compressed
        import gzip

        Path(DATA).write_bytes(gzip.decompress(Path(DATA + ".gz").read_bytes()))
        volume.commit()
    for need in (f"{MODEL_DIR}/config.json", DATA):
        if not Path(need).exists():
            raise RuntimeError(f"{need} is not on the Volume")
    if Path(out_dir).exists() and any(Path(out_dir).iterdir()):
        raise RuntimeError(f"{out_dir} is not empty: name another RUN or remove it")
    for sub in ("hf/datasets", "tmp", "checkpoints"):
        Path(MNT, sub).mkdir(parents=True, exist_ok=True)
    if RUNS[run].get("method") == "embedding":
        os.chdir("/workspace")
        entries = {**RUNS[run]["config"], **{k: v for k, v in changes.items() if k in ("max_steps",)}}
        print("run", run, entries)
        start = time.time()
        result = wh.launch(
            wh.LaunchRequest(
                method=wh.TrainingMethod.EMBEDDING,
                config=wh.InlineConfig(
                    model_name_or_path=MODEL_DIR,
                    output_dir=Path(out_dir),
                    dataset=(DATA,),
                    extra=tuple(wh.ConfigEntry(key=k, value=v) for k, v in entries.items()),
                ),
            )
        )
        volume.commit()
        print(f"exit {result.returncode} after {(time.time() - start) / 60:.1f} minutes")
        print("saved:", sorted(str(p.relative_to(out_dir)) for p in Path(out_dir).rglob("*.safetensors")))
        return result.returncode
    template, prefix = prepare(Path(MODEL_DIR, "chat_template.jinja").read_text(encoding="utf-8"))
    Path(TEMPLATE).write_text(template, encoding="utf-8")
    with open(DATA, "rb") as f:
        print("data sha256", hashlib.file_digest(f, "sha256").hexdigest())

    peak, stop = [0], threading.Event()

    def watch():
        while not stop.wait(2):
            r = subprocess.run(
                ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                capture_output=True,
                text=True,
            )
            if r.returncode == 0:
                peak[0] = max(peak[0], int(r.stdout.split()[0]))

    threading.Thread(target=watch, daemon=True).start()
    os.chdir("/workspace")
    entries = {**CONFIG, "assistant_message_template": prefix, **RUNS[run]["config"], **changes}
    print("run", run, {k: entries[k] for k in ("lora_target_modules", "learning_rate", "num_train_epochs")})
    start = time.time()
    result = wh.sft(
        wh.InlineConfig(
            model_name_or_path=MODEL_DIR,
            output_dir=Path(out_dir),
            dataset=(DATA,),
            extra=tuple(wh.ConfigEntry(key=k, value=v) for k, v in entries.items()),
        )
    )
    stop.set()
    volume.commit()
    print(
        f"exit {result.returncode} after {(time.time() - start) / 60:.1f} minutes, "
        f"peak GPU memory {peak[0]} MiB as nvidia-smi sees it"
    )
    adapters = sorted(str(p) for p in Path(out_dir).rglob("adapter_model.safetensors"))
    print("adapters:", adapters)
    return result.returncode or (0 if adapters else 1)


GPU = dict(
    image=image, gpu="B200", cpu=8, memory=65536, volumes={MNT: volume}, retries=0, max_containers=1
)


@app.function(timeout=12 * 60, **GPU)
def check(run: str, steps: int = 3) -> int:
    return _run(run, paths(run)["check"], max_steps=steps, warmup_steps=1, logging_steps=1,
                save_strategy="steps", save_steps=steps)


@app.function(volumes={MNT: volume}, cpu=2, memory=8192, timeout=900, retries=0)
def repeat_rows(run: str, packed: bytes) -> str:
    """Write the run's mix: its source mix, then the listed lines once more.

    The list is zlib-compressed JSON of 0-based line numbers, so only it
    crosses the network (the Mac's uploads stalled on 2026-12-02).
    """
    import json
    import zlib

    src = Path(MNT, "data", RUNS[run]["repeat_from"], "train.messages.jsonl")
    dst = Path(paths(run)["data"])
    if dst.exists():
        raise RuntimeError(f"{dst} exists")
    lines = src.read_bytes().splitlines(keepends=True)
    extra = json.loads(zlib.decompress(packed))
    dst.parent.mkdir(parents=True, exist_ok=True)
    out = b"".join(lines) + b"".join(lines[i] for i in extra)
    dst.write_bytes(out)
    volume.commit()
    return (
        f"{dst}: {len(lines)} + {len(extra)} rows, "
        f"source sha256 {hashlib.sha256(b''.join(lines)).hexdigest()}, "
        f"sha256 {hashlib.sha256(out).hexdigest()}"
    )


@app.function(image=image, volumes={MNT: volume}, cpu=8, memory=65536, timeout=1800, retries=0)
def strip_audio(name: str) -> str:
    """Copy a Gemma 4 model without its audio tower: config, weights, the rest as is."""
    import json
    import shutil

    from safetensors import safe_open
    from safetensors.torch import save_file

    src, dst = Path(MNT, "models", TEXT_ONLY[name]), Path(MNT, "models", name)
    if dst.exists():
        raise RuntimeError(f"{dst} exists")
    dst.mkdir(parents=True)
    config = json.loads((src / "config.json").read_text())
    config["audio_config"] = None
    (dst / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    dropped = kept = 0
    for f in sorted(src.glob("*.safetensors")):
        tensors = {}
        with safe_open(f, framework="pt") as r:
            for k in r.keys():
                if "audio" in k:
                    dropped += 1
                    continue
                tensors[k] = r.get_tensor(k)
                kept += 1
        save_file(tensors, dst / f.name, metadata={"format": "pt"})
    index = src / "model.safetensors.index.json"
    if index.exists():
        data = json.loads(index.read_text())
        data["weight_map"] = {k: v for k, v in data["weight_map"].items() if "audio" not in k}
        (dst / index.name).write_text(json.dumps(data, indent=2) + "\n")
    for f in src.iterdir():
        if f.is_file() and f.suffix not in (".safetensors",) and f.name not in ("config.json", index.name):
            shutil.copyfile(f, dst / f.name)
    volume.commit()
    return f"{name}: kept {kept} tensors, dropped {dropped} audio tensors"


@app.function(image=image, volumes={MNT: volume}, cpu=8, memory=65536, timeout=1800, retries=0)
def strip_vision(run: str) -> str:
    """Save a merged Gemma 4 model as text-only Gemma 4: merged/<run> to merged/<run>-text.

    The model reads text only (the training and the readouts never send an image).
    The vision encoder, its projection and the audio leftovers are dropped; the
    language model's weights lose their 'model.language_model.' prefix and the text
    config becomes the config (Gemma4ForCausalLM), the form vLLM and transformers
    load without a vision config.
    """
    import json
    import shutil

    from safetensors import safe_open
    from safetensors.torch import save_file

    src = Path(paths(run)["merged"])
    dst = Path(str(src) + "-text")
    if dst.exists():
        raise RuntimeError(f"{dst} exists")
    dst.mkdir(parents=True)
    full = json.loads((src / "config.json").read_text())
    config = dict(full["text_config"])
    config["architectures"] = ["Gemma4ForCausalLM"]
    config["model_type"] = "gemma4_text"
    for k in ("dtype", "transformers_version", "eos_token_id", "tie_word_embeddings"):
        if k in full and k not in config:
            config[k] = full[k]
    (dst / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    prefix, weight_map, dropped, kept = "model.language_model.", {}, 0, 0
    for f in sorted(src.glob("*.safetensors")):
        tensors = {}
        with safe_open(f, framework="pt") as r:
            for k in r.keys():
                if not k.startswith(prefix):
                    dropped += 1
                    continue
                name = "model." + k[len(prefix):]
                tensors[name] = r.get_tensor(k)
                weight_map[name] = f.name
                kept += 1
        save_file(tensors, dst / f.name, metadata={"format": "pt"})
    (dst / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": weight_map}, indent=2) + "\n")
    for name in ("chat_template.jinja", "generation_config.json", "tokenizer.json", "tokenizer_config.json", "REVISION"):
        if (src / name).exists():
            shutil.copyfile(src / name, dst / name)
    volume.commit()
    size = sum(f.stat().st_size for f in dst.glob("*.safetensors"))
    return f"{dst}: kept {kept} tensors, dropped {dropped} (vision), {size / 1e9:.2f} GB of weights"


@app.function(timeout=240 * 60, **GPU)
def train(run: str) -> int:
    # One timeout for every run: gold-v1b-mlp-e3 is about 1.5 hours; gold-v1-r64 took 25 minutes.
    return _run(run, paths(run)["out"], max_steps=-1)


@app.function(
    image=image, cpu=8, memory=32768, volumes={MNT: volume}, timeout=3600, retries=0
)
def merge(run: str, step: int = 0) -> None:
    import os
    import re
    import shutil
    import subprocess

    OUT_DIR, MERGED_DIR = paths(run)["out"], paths(run)["merged"]
    found = [p.parent for p in Path(OUT_DIR).rglob("adapter_model.safetensors")]
    if not found:
        raise RuntimeError(f"no adapter under {OUT_DIR}")

    def step_of(d):
        m = re.fullmatch(r"checkpoint-(\d+)", d.name)
        return int(m.group(1)) if m else float("inf")

    adapter = max(found, key=step_of) if not step else Path(OUT_DIR, f"checkpoint-{step}")
    if step:
        MERGED_DIR = f"{MERGED_DIR}-step{step}"
    if Path(MERGED_DIR).exists():
        raise RuntimeError(f"{MERGED_DIR} exists")
    print("merging", adapter)
    os.chdir("/workspace")
    subprocess.run(
        [
            "python",
            "scripts/after_training/merge_peft_adapters.py",
            f"--adapter_dir={adapter}",
            f"--output_dir={MERGED_DIR}",
            "--streaming",
        ],
        check=True,
    )
    # Serve both models under the same files; the training template is for training only.
    for name in (
        "chat_template.jinja",
        "generation_config.json",
        "processor_config.json",
        "tokenizer.json",
        "tokenizer_config.json",
    ):
        shutil.copyfile(Path(model_dir(run), name), Path(MERGED_DIR, name))
    volume.commit()
    print(sorted(p.name for p in Path(MERGED_DIR).iterdir()))


@app.function(
    image=modal.Image.debian_slim().pip_install("huggingface_hub[hf_xet]>=0.34"),
    volumes={MNT: volume},
    cpu=4,
    memory=8192,
    timeout=3600,
    retries=0,
)
def fetch(run: str) -> str:
    """Download the run's base model to the Volume at its current revision."""
    from huggingface_hub import HfApi, snapshot_download

    name = RUNS[run].get("model", "gemma-4-26b-a4b-it")
    sha = REVISIONS.get(name) or HfApi().model_info(MODELS[name]).sha
    if Path(model_dir(run), "config.json").exists():
        raise RuntimeError(f"{model_dir(run)} is already on the Volume")
    snapshot_download(MODELS[name], revision=sha, local_dir=model_dir(run))
    Path(model_dir(run), "REVISION").write_text(sha + "\n")
    volume.commit()
    return f"{MODELS[name]} {sha}"


@app.local_entrypoint()
def main(run: str, stage: str, data: str = "out/mix/gold-v1/train.messages.jsonl", step: int = 0) -> None:
    code = 0
    where = paths(run)
    if stage == "upload":
        dest = where["data"][len(MNT) :]
        if data.endswith(".gz"):  # the run unpacks it on the Volume
            import gzip

            print("data sha256", hashlib.sha256(gzip.decompress(Path(data).read_bytes())).hexdigest())
            dest += ".gz"
        else:
            print("data sha256", hashlib.sha256(Path(data).read_bytes()).hexdigest())
        with volume.batch_upload(force=False) as batch:
            batch.put_file(data, dest)
    elif stage == "fetch":
        print(fetch.remote(run))
    elif stage == "repeat":  # --data: the compressed list of lines to repeat
        print(repeat_rows.remote(run, Path(data).read_bytes()))
    elif stage == "strip-vision":
        print(strip_vision.remote(run))
    elif stage == "strip-audio":
        print(strip_audio.remote(RUNS[run]["model"]))
    elif stage == "check":
        code = check.remote(run, step or 3)  # --step N: a longer check
    elif stage == "train":
        code = train.remote(run)
    elif stage == "merge":
        merge.remote(run, step)
    else:
        raise SystemExit("--stage is fetch, strip-audio, strip-vision, repeat, upload, check, train or merge")
    if code:
        raise SystemExit(code)
