PY ?= python
EXECUTE ?=

.PHONY: help install pipeline smoke notebooks test clean
help:
	@echo "make install | pipeline | smoke | notebooks [EXECUTE=1] | test | clean"

install:
	$(PY) -m pip install -r requirements.txt

pipeline:            ## real data in data/raw
	$(PY) scripts/run_pipeline.py --stage all

smoke:               ## synthetic data, separate output folders (NOT results)
	$(PY) scripts/run_pipeline.py --config configs/synthetic.yaml --stage all --make-synthetic

notebooks:
	NIDS_CONFIG=$${NIDS_CONFIG:-configs/config.yaml} $(PY) scripts/build_notebooks.py $(if $(EXECUTE),--execute,)

test:
	$(PY) -m pytest -q

clean:
	rm -rf data/synthetic results/synthetic docs/generated/synthetic .pytest_cache
