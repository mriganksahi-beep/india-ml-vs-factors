# Data layer. Later stages (features, model, evaluation, report) are added as they are built.
PY ?= python

.PHONY: test reference releases bhavcopy prices membership data

test:
	$(PY) -m pytest -q

reference:          ## official anchor list + symbol changes -> data/reference/
	$(PY) scripts/fetch_reference.py

releases:           ## NSE Indices press releases -> draft events for review
	$(PY) scripts/collect_index_releases.py

bhavcopy:           ## daily NSE bhavcopies (resumable, ~2 hours first time)
	$(PY) scripts/fetch_bhavcopy.py

prices: bhavcopy    ## adjusted daily panel + audits -> data/interim/
	$(PY) scripts/build_prices.py

membership:         ## point-in-time Nifty 500 from reviewed events + accuracy check
	$(PY) scripts/check_membership.py

data: reference prices membership
