"""Stage B's decide readout through transformers, in bf16 and with the weights in 4 bits (bitsandbytes NF4).

    uvx modal run train/quant_modal.py --side dev --model-dir /mnt/halo/merged/e2b-stage-b-text --name e2b-stage-b-text
    uvx --from modal python -m train.decide fetch --via modal --side dev --name e2b-stage-b-text.hf-bf16 e2b-stage-b-text.hf-nf4

An estimate of what 4-bit weights cost the model, not the phone's own build:
LiteRT-LM converts and quantizes with its own int4 scheme. Both reads go through
the same code, so the difference is the quantization alone. The read is
predict_modal.decide's (chat template, thinking off, 'Answer:', the
log-probabilities of ' A', ' B', ...), here from the full distribution rather
than vLLM's top 20. The rows are the ones train.decide staged on the Volume
(preds/stage-b-<side>.rows.json); results land as preds/<name>.hf-<mode>.decide.json.
"""
import json
from pathlib import Path

import modal

MNT = "/mnt/halo"
app = modal.App("halo-quant")
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)
image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.1")
    .entrypoint([])
    .run_commands("pip install 'bitsandbytes>=0.46'")
)


@app.function(image=image, gpu="H100", cpu=8, memory=65536, volumes={MNT: volume}, timeout=60 * 60,
              retries=0, max_containers=1)
def decide_hf(rows_path: str, model_dir: str, save_as: str, mode: str, batch: int = 1) -> dict:
    import time

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    rows = json.loads(Path(rows_path).read_text(encoding="utf-8"))
    tok = AutoTokenizer.from_pretrained(model_dir)
    tok.padding_side = "left"
    kw = dict(dtype=torch.bfloat16, device_map="cuda", attn_implementation="sdpa")
    if mode == "nf4":
        kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                       bnb_4bit_compute_dtype=torch.bfloat16)
    t0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(model_dir, **kw).eval()
    mem = torch.cuda.memory_allocated() / 1e9
    prompts = [tok.apply_chat_template([{"role": "user", "content": r["user"]}], tokenize=False,
                                       add_generation_prompt=True, enable_thinking=False) + "Answer:" for r in rows]
    letter_ids = {}
    for r in rows:
        for l in r["labels"]:
            if l not in letter_ids:
                ids = tok.encode(" " + l, add_special_tokens=False)
                if len(ids) != 1:
                    raise RuntimeError(f"' {l}' is {len(ids)} tokens")
                letter_ids[l] = ids[0]
    res = []
    with torch.inference_mode():
        for b in range(0, len(rows), batch):
            enc = tok(prompts[b:b + batch], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
            lp = torch.log_softmax(model(**enc).logits[:, -1, :].float(), dim=-1).cpu()
            for k, r in enumerate(rows[b:b + batch]):
                res.append({"id": r["id"], "logprobs": [float(lp[k, letter_ids[l]]) for l in r["labels"]]})
    out = {"rows": res, "mode": mode, "weights_gb_on_gpu": round(mem, 2), "seconds": round(time.time() - t0, 1),
           "first_prompt": prompts[0]}
    path = Path(MNT) / "preds" / f"{save_as}.hf-{mode}.decide.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    volume.commit()
    return {"rows": len(res), "mode": mode, "weights_gb_on_gpu": out["weights_gb_on_gpu"], "seconds": out["seconds"]}


@app.local_entrypoint()
def main(side: str, model_dir: str, name: str, batch: int = 1) -> None:
    """batch 1 by default: left padding in a batch moved some rows' log-probabilities (2026-12-09)."""
    rows = f"{MNT}/preds/stage-b-{side}.rows.json"
    for mode in ("bf16", "nf4"):
        print(decide_hf.remote(rows, model_dir, f"{name}.b{batch}", mode, batch))
