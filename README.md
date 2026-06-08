# dpo-toy

A small, honest, reproducible DPO (Direct Preference Optimization) pipeline:
fine-tune a tiny instruct model toward a *compliant e-banking assistant*
behavior, and measure the before/after on a frozen held-out split.

The value is a CORRECT, reproducible post-training pipeline + an honestly
measured shift, not scale and not a big number.

- Model: Qwen2.5-0.5B-Instruct + LoRA, via TRL DPOTrainer (ref = adapter-disabled base).
- Data: SYNTHETIC, generic e-banking compliance preference pairs across 8 behavior
  categories. Constructed, not collected, no real institution/customer data.
  Labels by construction (no leakage).
- Metric: held-out preference accuracy (base ~50% -> trained), reward-margin shift,
  per-category breakdown, qualitative pairs.

## Layout
- src/gen_data.py    build + freeze data/prefs.jsonl + data/test.jsonl (seed=42)
- src/eval_prefs.py  implicit-reward preference accuracy on the frozen test split
- src/train_dpo.py   LoRA DPO training
- data/              frozen, committed datasets (the versioned artifact)
- out/               checkpoints + reports (gitignored)

## Reproduce
    make repro
