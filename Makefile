PY=.venv/bin/python
SEED?=42

data:
	$(PY) src/gen_data.py --seed $(SEED)

baseline:
	$(PY) src/eval_prefs.py --model Qwen/Qwen2.5-0.5B-Instruct --split data/test.jsonl --tag base

train:
	$(PY) src/train_dpo.py --seed $(SEED)

eval:
	$(PY) src/eval_prefs.py --adapter out/dpo-lora --split data/test.jsonl --tag trained

repro: baseline train eval
	@echo "done: see out/ for results"

.PHONY: data baseline train eval repro
