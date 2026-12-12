"""System One as a LiteRT-LM file, to measure it against the phone's stock reader.

    uvx modal run train/litert_modal.py --stage assemble
    uvx modal run --detach train/litert_modal.py --stage export --runs s1-octav,s1-mixed48,stock-octav
    uvx modal run train/litert_modal.py --stage probe --vocab 262144 --dim 1536 --wait 600
    uvx modal volume get halo-runs litert/<run>-v1/model.litertlm <dir on the Mac>

The question (workspace `docs/runbooks/halo-system-one.md`, "On the phone:
LiteRT-LM"): can the fine-tuned E2B replace the stock `gemma-4-E2B-it.litertlm`
that `cofferdam-app` ships as Cofferdam Local's reader? Nothing here ships a
model; the files are measured on the Mac (`train/litert_decide.py`, the
real-resume benchmark).

`assemble` follows LiteRT-LM's `colabs/Gemma4_E2B_TorchTPU_Fine_Tuning.ipynb`,
Step 5: the tuned language model (merged/e2b-stage-b-text, text-only
Gemma4ForCausalLM, keys `model.*`) goes back beside the stock E2B's vision and
audio towers (models/gemma-4-e2b-it at the pinned revision, keys
`model.language_model.*`), every language-model tensor replaced and counted.

`export` is the notebook's Step 6 (its OCTAV recipes and its scale floor) with
a context of 16,384 tokens, the reader's (`litert-answers.py --max-num-tokens
16384`), in place of its 2,048, and with the default converter (`--converter
v1`, `use_v2=False`). The notebook's Converter V2 hangs on this model: tf-nightly
2.23.0.dev20261203's `convert_mlir_bytecode` sat idle for over an hour on all
four runs (2026-12-09), and `probe` reproduces it on the 262,144 x 1,536
embedding alone (V2 past 600 s, V1 in 2 s). V1 takes about 13 minutes a run.
Runs:

  s1-octav          System One, dynamic_wi4b32_octav_afp32 (the notebook's default)
  s1-mixed48        System One, gemma4_mixed48_b32_octav (per-layer embeddings at 8 bits)
  stock-octav       the stock E2B through the same recipe: the control, so a
                    difference is the fine-tune's and not the exporter's
  s1-octav-verify   s1-octav with a `verify` signature (4 tokens, as the stock
                    file's) and the stock file's cache shape (32,003, no ring
                    buffer), to try the stock MTP drafter beside it

The stock file (litert-community, 2026-04-28) has an int8 KV cache that its
drafter reads (layers 13 and 14); the public exporter writes no int8 cache, so
s1-octav-verify measures whether the drafter can be reused at all. With V1 it
fails while tracing `verify` (gpu_sdpa's `mark_inputs` gets a None input), so
the tuned file has no drafter.

CPU only. Each export runs in its own container (16 cores, 96 GiB) and writes
litert/<run>-v1/model.litertlm and litert/<run>-v1/export.json (versions, settings,
seconds, size) on the Volume.
"""
import json
from pathlib import Path

import modal

MNT = "/mnt/halo"
STOCK = f"{MNT}/models/gemma-4-e2b-it"
STOCK_REVISION = "4adf15748de9e1a0097b6274cee9c15836c41c37"
TUNED = f"{MNT}/merged/e2b-stage-b-text"
ASSEMBLED = f"{MNT}/litert/system-one-hf"
OUT = f"{MNT}/litert"
CONTEXT = 16384

app = modal.App("halo-litert")
volume = modal.Volume.from_name("halo-runs", version=2)

# The notebook's packages, the nightlies pinned to the dates read on 2026-12-09.
# The runs of that day took torch's CPU-only wheel from PyTorch's own index; the
# same version from PyPI carries CUDA libraries this CPU image never loads.
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch==2.10.0")
    .pip_install(
        "litert-torch-nightly==0.11.0.dev20261207",
        "litert-quantizer-nightly==0.13.0.dev20261209",
        "litert-lm-api-nightly==0.21.0.dev20261207",
        "litert-lm-builder==0.20.1",
        "litert-converter==0.6.0",
        "tf-nightly",
        "safetensors>=0.4.5",
        "huggingface_hub>=0.28.0",
    )
    .run_commands("pip uninstall -y torchvision torchaudio || true")
)

RUNS = {
    "s1-octav": dict(src=ASSEMBLED, recipe="dynamic_wi4b32_octav_afp32"),
    "s1-mixed48": dict(src=ASSEMBLED, recipe="gemma4_mixed48_b32_octav"),
    "stock-octav": dict(src=STOCK, recipe="dynamic_wi4b32_octav_afp32"),
    "s1-octav-verify": dict(src=ASSEMBLED, recipe="dynamic_wi4b32_octav_afp32", verify=True),
}


@app.function(image=image, cpu=8, memory=65536, volumes={MNT: volume}, timeout=3600, retries=0)
def assemble() -> dict:
    import shutil

    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    rev = Path(STOCK, "REVISION").read_text().strip()
    if rev != STOCK_REVISION:
        raise RuntimeError(f"stock E2B on the Volume is {rev}, not {STOCK_REVISION}")
    dst = Path(ASSEMBLED)
    if (dst / "model.safetensors").exists():
        raise RuntimeError(f"{dst} exists")
    dst.mkdir(parents=True, exist_ok=True)

    tuned = {}
    for f in sorted(Path(TUNED).glob("*.safetensors")):
        with safe_open(f, framework="pt") as r:
            for k in r.keys():
                if not k.startswith("model."):
                    raise RuntimeError(f"unexpected tuned key {k}")
                tuned["model.language_model." + k[len("model."):]] = r.get_tensor(k)

    merged, replaced, changed, towers, max_diff = {}, 0, 0, 0, 0.0
    for f in sorted(Path(STOCK).glob("*.safetensors")):
        with safe_open(f, framework="pt") as r:
            for k in r.keys():
                t = r.get_tensor(k)
                if k in tuned:
                    u = tuned.pop(k)
                    if u.shape != t.shape or u.dtype != t.dtype:
                        raise RuntimeError(f"{k}: tuned {u.shape} {u.dtype}, stock {t.shape} {t.dtype}")
                    replaced += 1
                    if not torch.equal(u, t):
                        changed += 1
                        max_diff = max(max_diff, (u.float() - t.float()).abs().max().item())
                    merged[k] = u
                else:
                    if k.startswith("model.language_model."):
                        raise RuntimeError(f"{k} is in the stock language model but not in the tuned one")
                    towers += 1
                    merged[k] = t
    if tuned:
        raise RuntimeError(f"{len(tuned)} tuned tensors have no stock counterpart, e.g. {next(iter(tuned))}")
    save_file(merged, dst / "model.safetensors", metadata={"format": "pt"})
    for p in Path(STOCK).iterdir():
        if p.is_file() and not p.name.endswith(".safetensors") and p.name != "model.safetensors.index.json":
            shutil.copyfile(p, dst / p.name)
    out = dict(replaced=replaced, changed=changed, unchanged=replaced - changed, towers=towers,
               max_abs_diff=max_diff, gb=round((dst / "model.safetensors").stat().st_size / 1e9, 2))
    (dst / "assemble.json").write_text(json.dumps(out, indent=1) + "\n")
    volume.commit()
    return out


def _register_recipes():
    """The notebook's scale floor and its two OCTAV recipes, as it registers them."""
    import numpy as np
    from litert_quantizer.algorithms.uniform_quantize import uniform_quantize_tensor as uqt
    from litert_torch.generative.export_hf.core import quantization as q

    orig = uqt.tensor_zp_scale_from_min_max

    def floor(*args, **kwargs):
        zp, scale = orig(*args, **kwargs)
        granularity = kwargs.get("granularity", args[4] if len(args) > 4 else None)
        if granularity is not None and uqt.is_blockwise(granularity):
            scale = np.maximum(scale, np.float32(6.58e-5))
        return zp, scale

    uqt.tensor_zp_scale_from_min_max = floor
    rlib = q.recipe_lib

    def octav():
        return rlib.dynamic_wi4b32_afp32() + rlib.dynamic_wi4b32_afp32(
            algorithm_key=rlib.AlgorithmName.OCTAV, operation_name=rlib.TFLOperationName.FULLY_CONNECTED)

    def mixed48():
        return (rlib.dynamic_wi4b32_afp32()
                + rlib.dynamic_wi4b32_afp32(algorithm_key=rlib.AlgorithmName.OCTAV,
                                            operation_name=rlib.TFLOperationName.FULLY_CONNECTED)
                + rlib.dynamic_wi8c_afp32(algorithm_key=rlib.AlgorithmName.OCTAV, regex="per_layer",
                                          operation_name=rlib.TFLOperationName.FULLY_CONNECTED))

    for name, fn in (("dynamic_wi4b32_octav_afp32", octav), ("gemma4_mixed48_b32_octav", mixed48)):
        q._LOCAL_QUANTIZATION_RECIPES[name] = fn
        setattr(rlib, name, fn)
    return q


@app.function(image=image, cpu=16, memory=98304, volumes={MNT: volume}, timeout=75 * 60, retries=0)
def export(run: str, converter: str = "v1") -> dict:
    import importlib.metadata as md
    import logging
    import shutil
    import time

    from litert_torch.generative.export_hf import export as export_hf

    logging.getLogger("transformers").setLevel(logging.CRITICAL)
    spec = RUNS[run]
    q = _register_recipes()
    if spec["recipe"] not in q._LOCAL_QUANTIZATION_RECIPES:
        raise RuntimeError(f"recipe {spec['recipe']} did not register")
    out_dir = Path(OUT, run if converter == "v2" else f"{run}-{converter}")
    if (out_dir / "model.litertlm").exists():
        raise RuntimeError(f"{out_dir}/model.litertlm exists")
    work = Path("/tmp/export", run)
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)

    settings = dict(
        quantization_recipe=spec["recipe"],
        vision_encoder_quantization_recipe="dynamic_wi8c_afp32",
        audio_encoder_quantization_recipe="dynamic_wi8c_afp32",
        task="multimodal_lm",
        export_vision_encoder=True,
        export_audio_encoder=False,
        use_bool_mask=True,
        apply_gpu_composites=True,
        use_sdpa_composite=True,
        use_rope_composite=True,
        prefill_lengths=[128, 1024],
        keep_temporary_files=False,
        gemma4_vision_max_soft_tokens=280,
        use_v2=converter == "v2",
    )
    if spec.get("verify"):
        settings |= dict(cache_length=32003, llm_metadata_max_num_tokens_override=CONTEXT,
                         assistant_model="stock-mtp-drafter", mtp_verifier_step=4)
    else:
        settings |= dict(cache_length=CONTEXT, llm_metadata_max_num_tokens_override=CONTEXT,
                         sliding_window_ring_buffer_size=512)
    t0 = time.time()
    export_hf.export(model=spec["src"], output_dir=str(work), **settings)
    seconds = round(time.time() - t0)
    files = sorted(work.rglob("*.litertlm"))
    if len(files) != 1:
        raise RuntimeError(f"expected one .litertlm, found {[str(f) for f in files]}")
    out_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(files[0], out_dir / "model.litertlm")
    versions = {}
    for p in ("litert-torch-nightly", "litert-quantizer-nightly", "litert-lm-api-nightly", "litert-lm-builder",
              "litert-converter", "tf-nightly", "torch", "transformers"):
        try:
            versions[p] = md.version(p)
        except md.PackageNotFoundError:
            versions[p] = None
    info = dict(run=run, converter=converter, src=spec["src"], seconds=seconds, bytes=(out_dir / "model.litertlm").stat().st_size,
                settings=settings, versions=versions)
    (out_dir / "export.json").write_text(json.dumps(info, indent=1) + "\n")
    volume.commit()
    return info


PROBE = """
import sys, torch, litert_torch
class M(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.e = torch.nn.Embedding(int(sys.argv[2]), int(sys.argv[3]))
    def forward(self, ids):
        return self.e(ids)
m = M().eval()
litert_torch.convert(m, (torch.zeros((1, 8), dtype=torch.int32),), use_v2=sys.argv[1] == "v2").export("/tmp/p.tflite")
print("ok", sys.argv[1])
"""


@app.function(image=image, cpu=8, memory=32768, timeout=1800, retries=0)
def probe(vocab: int = 1024, dim: int = 64, wait: int = 180) -> dict:
    """Converts a tiny embedding with Converter V2 and with the default converter, each under a timeout:
    the exports of 2026-12-09 stopped, idle, inside tf-nightly's convert_mlir_bytecode on the embedder."""
    import importlib.metadata as md
    import subprocess

    out = {"tf-nightly": md.version("tf-nightly")}
    for mode in ("v2", "v1"):
        try:
            p = subprocess.run(["python", "-c", PROBE, mode, str(vocab), str(dim)], capture_output=True, text=True, timeout=wait)
            out[mode] = (p.returncode, p.stdout[-300:], p.stderr[-600:])
        except subprocess.TimeoutExpired:
            out[mode] = f"timeout after {wait} s"
    return out


@app.local_entrypoint()
def main(stage: str, runs: str = "", converter: str = "v1", vocab: int = 1024, dim: int = 64, wait: int = 180):
    if stage == "probe":
        print(json.dumps(probe.remote(vocab, dim, wait), indent=1))
    elif stage == "assemble":
        print(json.dumps(assemble.remote(), indent=1))
    elif stage == "export":
        names = [r for r in runs.split(",") if r]
        for r in names:
            if r not in RUNS:
                raise SystemExit(f"unknown run {r}: {sorted(RUNS)}")
        for info in export.map(names, kwargs={"converter": converter}, return_exceptions=True):
            print(json.dumps(info, indent=1, default=str))
    else:
        raise SystemExit("--stage assemble | export")
