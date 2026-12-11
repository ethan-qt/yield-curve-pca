# Shortcuts. Run `make install` once, then `make data`, `make test`, `make app`.
PY := .venv/bin/python

.PHONY: install data refresh pca test lint app all

install:
	python3.11 -m venv .venv
	$(PY) -m pip install -r requirements.txt
	$(PY) -m pip install -e .

data:            ## download (or reuse cache), clean, save, write the sanity report
	$(PY) scripts/build_data.py

refresh:         ## force a fresh download, ignoring the cache
	$(PY) scripts/build_data.py --refresh

pca:             ## fit PCA, write charts and comparison tables
	$(PY) scripts/build_pca.py

test:
	$(PY) -m pytest -q

lint:
	$(PY) -m ruff check . && $(PY) -m ruff format --check .

app:
	.venv/bin/streamlit run app/streamlit_app.py

all:
	$(PY) scripts/build_all.py
