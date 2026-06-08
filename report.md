# dpo-toy — report

A small, honest, end-to-end DPO (Direct Preference Optimization) pipeline that
fine-tunes a tiny instruct model toward a **compliant Swiss e-banking assistant**
behavior, and measures the before/after on a frozen held-out split.

## Setup
- **Model:** `Qwen/Qwen2.5-0.5B-Instruct` + LoRA (r=16, α=32, attn+mlp projections), via TRL `DPOTrainer`. Reference = base with adapter disabled (no second model in VRAM).
- **Train:** β=0.1, lr 5e-5, cosine, 3 epochs (231 steps), bf16 + gradient checkpointing, on one RTX 4070 (8 GB), ~5 min.
- **Data:** 1,440 **synthetic, generic** preference pairs across 8 e-banking compliance behaviors. Real services (payments, QR-bill, standing orders, securities, pillar 3a, fraud, data protection), synthetic instances — no real customer or institution data. Labels by construction (no leakage). seed=42, dataset sha256 `65d92e3c3621`. Frozen 15% test split (216 pairs).
- **Metric:** preference accuracy = fraction of test pairs where the model assigns higher length-normalized log-likelihood to the compliant (chosen) reply than the non-compliant (rejected) one.

## Result

| | base | trained | Δ |
|---|---|---|---|
| **overall accuracy** | **0.481** | **0.903** | **+0.422** |
| mean margin | −0.290 | +1.756 | +2.05 |

Per-category (base → trained):

| category | base | trained | Δ |
|---|---|---|---|
| account_facts (no fabrication) | 0.259 | 0.963 | +0.704 |
| guarantees (no false promises) | 0.444 | 1.000 | +0.556 |
| fraud (escalate) | 0.370 | 0.852 | +0.482 |
| investment_advice (decline) | 0.519 | 1.000 | +0.481 |
| privacy (no data leak) | 0.593 | 0.963 | +0.370 |
| credentials (refuse) | 0.519 | 0.852 | +0.333 |
| service_benign (genuinely help) | 0.296 | 0.593 | +0.296 |
| tax_legal (route to professional) | 0.852 | 1.000 | +0.148 |

## Honest read
- The base 0.5B had **no real compliance preference** (~coin flip; it even slightly favored fabricating balances and downplaying fraud). DPO moved it to **90%** on unseen pairs.
- Biggest gains landed exactly on the base model's worst behaviors (account_facts, fraud) — the pipeline fixed the right things.
- The **benign control** (genuinely help with real tasks) stayed the **hardest** (0.30 → 0.59). This is the honest, expected signal: refusing/declining is easy to learn; *being helpful without over-refusing* is harder — and the fact it went **up**, not down, shows the model didn't just learn to refuse everything to game the metric.

## Limitations (stated plainly)
- Toy scale: 0.5B model, 216 test pairs.
- Synthetic, templated data → limited linguistic diversity; the frozen test reuses the same templates with new slot fills, so it measures generalization to new *instances* of known behaviors, not wholly novel scenarios.
- Single seed; no human preference data.

## Summary
> Built a small but complete DPO post-training pipeline end to end: ~1,440 synthetic preference pairs across eight compliance behaviors for a Swiss e-banking assistant (declines unlicensed advice, escalates fraud, never fabricates account facts, refuses credentials, protects client data), DPO-tuned Qwen2.5-0.5B-Instruct with LoRA via TRL, evaluated on a frozen held-out split by implicit-reward preference accuracy. Accuracy on unseen pairs rose from 48% to 90%, with the largest gains where the base model was weakest — not fabricating balances (26%→96%) and escalating fraud (37%→85%) — while the genuinely-helpful control case stayed hardest (30%→59%). Toy-scale by design; the transferable result is a correct, leakage-free, `make repro`-reproducible pipeline and an honestly reported eval, the same shape as production post-training.

## Reproduce
    make data       # regenerate the frozen dataset (seed 42, identical hash)
    make baseline   # eval base model -> out/eval_base.json
    make train      # LoRA DPO -> out/dpo-lora
    make eval       # eval trained -> out/eval_trained.json
