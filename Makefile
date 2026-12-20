# EVO-X3 playbook — small helper targets
PYTHON ?= python3
MODEL  ?= selfforge-35b

.PHONY: check verify bench

check:
	@bash -n scripts/*.sh
	@PYTHONDONTWRITEBYTECODE=1 $(PYTHON) -m py_compile scripts/bench_ollama.py scripts/query_lib.py scripts/check_links.py scripts/comfyui-models.py
	@PYTHONDONTWRITEBYTECODE=1 $(PYTHON) scripts/check_links.py
	@PYTHONDONTWRITEBYTECODE=1 $(PYTHON) -c "import json; d=json.load(open('techniques.json')); assert len(d['techniques']) >= 30; print('techniques.json OK:', len(d['techniques']), 'entries')"
	@PYTHONDONTWRITEBYTECODE=1 $(PYTHON) -c "import json; d=json.load(open('comfyui-models.json')); assert len(d['models']) >= 10; print('comfyui-models.json OK:', len(d['models']), 'models')"
	@echo "syntax OK"

verify:
	bash scripts/verify_ollama.sh

bench:
	$(PYTHON) scripts/bench_ollama.py --model $(MODEL) --drafts 0,1,2 --runs 3 --warmup
