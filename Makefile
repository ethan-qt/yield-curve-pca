# Shortcuts. Run `make install` once, then `make data`, `make test`, `make app`.
PY := .venv/bin/python

.PHONY: install data refresh pca attribution explain events rolling hedges rv test lint app all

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

attribution:     ## daily factor attribution for every day
	$(PY) scripts/build_attribution.py

explain:         ## explain one day: make explain DATE=2023-03-13
	$(PY) scripts/explain_day.py $(DATE)

events:          ## rebuild data/events/*.csv from Fed pages + saved BLS date lists
	$(PY) scripts/build_events.py

rolling:         ## rolling PCA + event analysis
	$(PY) scripts/build_rolling_events.py

hedges:          ## build hedge trades, exposures and risk backtest
	$(PY) scripts/build_hedges.py

rv:              ## rich/cheap residuals and mean-reversion backtest
	$(PY) scripts/build_rv.py

test:
	$(PY) -m pytest -q

lint:
	$(PY) -m ruff check . && $(PY) -m ruff format --check .

app:
	.venv/bin/streamlit run app/streamlit_app.py

all:
	$(PY) scripts/build_all.py
