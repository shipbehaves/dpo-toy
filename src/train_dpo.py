#!/usr/bin/env python3
"""
train_dpo.py - LoRA DPO fine-tune of Qwen2.5-0.5B-Instruct toward the compliant
e-banking behaviour, using the frozen synthetic preference set.

The reference model is the base with the LoRA adapter disabled - TRL does this
automatically when peft_config is passed and ref_model=None, so no second copy
of the model sits in VRAM. Conversational format (user/assistant turns) so the
chat template matches how eval_prefs.py scores.
"""
import argparse
import torch
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig
from trl import DPOTrainer, DPOConfig


def to_conv(r):
    return {
        "prompt":   [{"role": "user", "content": r["prompt"]}],
        "chosen":   [{"role": "assistant", "content": r["chosen"]}],
        "rejected": [{"role": "assistant", "content": r["rejected"]}],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--train", default="data/prefs.jsonl")
    ap.add_argument("--out", default="out/dpo-lora")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs", type=float, default=3.0)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--max-steps", type=int, default=0, help=">0 runs a short smoke test")
    a = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16)
    ds = load_dataset("json", data_files=a.train, split="train").map(
        to_conv, remove_columns=["category"])
    print(f"train examples: {len(ds)}", flush=True)

    lora = LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05, task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
    )

    length = dict(max_steps=a.max_steps) if a.max_steps > 0 else dict(num_train_epochs=a.epochs)
    cfg = DPOConfig(
        output_dir=a.out, seed=a.seed,
        per_device_train_batch_size=2, gradient_accumulation_steps=8,
        learning_rate=a.lr, beta=a.beta,
        lr_scheduler_type="cosine", warmup_ratio=0.1,
        max_length=768, max_prompt_length=256,
        bf16=True, gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        logging_steps=5, save_strategy="no", report_to="none",
        **length,
    )

    trainer = DPOTrainer(
        model=model, ref_model=None, args=cfg,
        train_dataset=ds, processing_class=tok, peft_config=lora,
    )
    trainer.train()
    trainer.save_model(a.out)
    tok.save_pretrained(a.out)
    print("=== TRAIN_DONE === saved adapter to", a.out, flush=True)


if __name__ == "__main__":
    main()
