"""Every training run's settings, and where its files sit in the run storage.

Standard library only: train/job.py reads it inside the Halo image, train/hf.py
on the Mac. ROOT is the storage the job mounts (the Hugging Face bucket
halo-runs at /outputs, MOUNT); every path below is under it.

  models/<name>/           a base model, fetched at a pinned revision
  data/<data>/<file>       a run's training file, built on the Mac
  checkpoints/<run>/       the adapters a run saves
  merged/<run>/            an adapter folded into its base
  preds/                   readouts (decide, predict)

Runs:

  e2b-stage-a   M3's knowledge stage: E2B without its audio tower on the gold
                mix with the nine requirement tasks seen twice (137,183 rows,
                sha256 25f73fb2; train/build_data.py stage-a), attention plus
                dense MLP, lr 1e-4, LoRA dropout 0.05.
  e2b-stage-b   M3's decision stage: a new LoRA on the merged Stage A model,
                80,772 decision rows in LiteRT-LM's Decision API layout plus
                10,000 Stage A rows replayed (90,772 rows, sha256 a3b452db;
                train/build_data.py stage-b).
  eg2-m1        M1: EmbeddingGemma 2 on the retrieval triplets (m1/halo_data.py:
                a train snap query, its concept's label, the hardest stock
                negative's label), MNRL with Matryoshka dimensions.
  *-check       the same, cut at a few steps (job.py check).

The 26B runs of 2026-11-30 to 2026-12-02 (gold-v1-r64, gold-v1b-mlp-e3) are in
git history with the Modal scripts that ran them; their checkpoints went with
the Modal account on 2026-12-07.
"""
import os

MOUNT = "/outputs"  # where a job mounts the bucket
ROOT = os.environ.get("HALO_ROOT", MOUNT)  # tests point it at a folder

MODELS = {
    "gemma-4-e2b-it": "google/gemma-4-E2B-it",
    "embeddinggemma-2": "google/embeddinggemma-2",
}
# The revisions the Modal runs used; fetch refuses another.
REVISIONS = {
    "gemma-4-e2b-it": "4adf15748de9e1a0097b6274cee9c15836c41c37",
    "embeddinggemma-2": "f9972ac22e696a105c482202646979e33e4b5a1e",
}
# Derived by job.py strip-audio: E2B without its audio tower, whose attention
# has no sdpa path in transformers 5.24 (the training data is text).
TEXT_ONLY = {"gemma-4-e2b-it-noaudio": "gemma-4-e2b-it"}

ATTENTION = ["q_proj", "k_proj", "v_proj", "o_proj"]
DENSE_MLP = ["mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"]

RUNS = {
    "e2b-stage-a": dict(
        data="gold-v1b-a",
        model="gemma-4-e2b-it-noaudio",
        config=dict(
            lora_target_modules=ATTENTION + DENSE_MLP,
            learning_rate=1e-4,
            lora_dropout=0.05,
            save_steps=600,
        ),
    ),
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
}

# SFT defaults. One optimizer step is 4 packed rows of 4,096 tokens.
CONFIG = dict(
    conversation_field="messages",
    train_on_completions_only=True,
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
    lora_target_modules=ATTENTION,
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


def run_of(name):
    """'<run>' or '<run>-check'."""
    base = name[: -len("-check")] if name.endswith("-check") else name
    if base not in RUNS:
        raise SystemExit(f"run is one of {sorted(RUNS)} (or <run>-check)")
    return base


def model_dir(run, root=ROOT):
    """A name under models/, or a path under the storage such as merged/<run>."""
    name = RUNS[run_of(run)]["model"]
    return f"{root}/{name}" if "/" in name else f"{root}/models/{name}"


def paths(run, root=ROOT):
    r = RUNS[run_of(run)]
    return dict(
        data=f"{root}/data/{r['data']}/{r.get('file', 'train.messages.jsonl')}",
        out=f"{root}/checkpoints/{run}",
        merged=f"{root}/merged/{run}",
    )
