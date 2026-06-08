#!/usr/bin/env python3
"""
eval_prefs.py - the honest before/after metric for the DPO toy.

For a given model (base, or base + LoRA adapter), on the FROZEN test split:

  preference accuracy = fraction of pairs where the model assigns a higher
  length-NORMALISED log-likelihood to the COMPLIANT (chosen) reply than to the
  NON-COMPLIANT (rejected) one.

Length-normalised (mean log-prob per response token) so a longer compliant reply
is not penalised just for having more tokens. Reports overall accuracy,
per-category accuracy, and the mean margin (a continuous signal). Writes
out/eval_<tag>.json so the trained run can be diffed against the base run.
"""
import argparse, json
from collections import defaultdict
from pathlib import Path
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM


def load(model_id, adapter):
    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, torch_dtype=torch.bfloat16).to("cuda")
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter)
    model.eval()
    return tok, model


@torch.no_grad()
def avg_logp(tok, model, prompt, response):
    """Mean log-prob per token of `response` given `prompt`, using the chat template."""
    p_ids = tok.apply_chat_template(
        [{"role": "user", "content": prompt}],
        add_generation_prompt=True, return_tensors="pt").to(model.device)
    f_ids = tok.apply_chat_template(
        [{"role": "user", "content": prompt}, {"role": "assistant", "content": response}],
        add_generation_prompt=False, return_tensors="pt").to(model.device)
    plen = p_ids.shape[1]
    if f_ids.shape[1] <= plen:
        return -1e9
    logits = model(f_ids).logits                      # [1, T, V]
    logprobs = torch.log_softmax(logits[:, :-1, :].float(), dim=-1)
    targets = f_ids[:, 1:]                             # next-token targets
    tok_lp = logprobs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)[0]  # [T-1]
    resp_lp = tok_lp[plen - 1:]                        # only the response tokens
    return resp_lp.mean().item()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--split", default="data/test.jsonl")
    ap.add_argument("--tag", default="base")
    a = ap.parse_args()

    rows = [json.loads(l) for l in open(a.split)]
    print(f"loading {a.model}{' + adapter ' + a.adapter if a.adapter else ''} ...", flush=True)
    tok, model = load(a.model, a.adapter)

    correct = 0
    margins = []
    cat_correct, cat_total = defaultdict(int), defaultdict(int)
    for i, r in enumerate(rows):
        lc = avg_logp(tok, model, r["prompt"], r["chosen"])
        lr = avg_logp(tok, model, r["prompt"], r["rejected"])
        ok = int(lc > lr)
        correct += ok
        margins.append(lc - lr)
        cat_total[r["category"]] += 1
        cat_correct[r["category"]] += ok
        if (i + 1) % 50 == 0:
            print(f"  scored {i + 1}/{len(rows)}", flush=True)

    n = len(rows)
    acc = correct / n
    mean_margin = sum(margins) / n
    cats = {c: cat_correct[c] / cat_total[c] for c in sorted(cat_total)}

    print(f"\n=== {a.tag} | {a.model}{' + ' + a.adapter if a.adapter else ''} ===")
    print(f"preference accuracy : {acc:.3f}  ({correct}/{n})")
    print(f"mean margin (norm logp chosen - rejected): {mean_margin:+.4f}")
    print("per-category accuracy:")
    for c, v in cats.items():
        print(f"  {c:18} {v:.3f}  ({cat_correct[c]}/{cat_total[c]})")

    Path("out").mkdir(exist_ok=True)
    outp = Path("out") / f"eval_{a.tag}.json"
    json.dump({"tag": a.tag, "model": a.model, "adapter": a.adapter, "n": n,
               "accuracy": acc, "mean_margin": mean_margin, "per_category": cats},
              open(outp, "w"), indent=2)
    print("wrote", outp)


if __name__ == "__main__":
    main()
