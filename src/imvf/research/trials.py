"""Append-only log of every configuration evaluated on the development period.

The deflated Sharpe ratio (investigation 6) needs the number of trials actually
run, so every evaluated configuration - kept or discarded - is logged here.
"""
from __future__ import annotations

import csv
import datetime as dt
import json

from imvf.config import repo_path

LOG = "results/trial_log.csv"
FIELDS = ["timestamp", "investigation", "name", "config", "horizon", "mean_ic", "ci_low", "ci_high",
          "sharpe_net", "notes"]


def log_trial(investigation: str, name: str, config: dict, horizon: int, mean_ic=None, ci_low=None,
              ci_high=None, sharpe_net=None, notes: str = "") -> None:
    path = repo_path(LOG)
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    with open(path, "a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        if new:
            w.writeheader()
        w.writerow({"timestamp": dt.datetime.now().isoformat(timespec="seconds"), "investigation": investigation,
                    "name": name, "config": json.dumps(config, sort_keys=True), "horizon": horizon,
                    "mean_ic": mean_ic, "ci_low": ci_low, "ci_high": ci_high, "sharpe_net": sharpe_net,
                    "notes": notes})
