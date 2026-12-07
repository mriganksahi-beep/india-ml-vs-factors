"""Build the research panels (development and sealed holdout) and print coverage checks."""
import pandas as pd

from imvf.research.features import FEATURES
from imvf.research.labels import HORIZONS
from imvf.research.panel import build_panels

panels = build_panels()
dev = panels["dev"]
print("\ncoverage in the development universe (share of stock-days with a value):")
cov = dev[FEATURES + [f"fwd_{h}" for h in HORIZONS] + ["liq_bucket"]].notna().mean()
print(cov.round(4).to_string())
print("\nlabels ending after the last trade (cash rule):",
      {h: int(dev[f"exit_after_last_trade_{h}"].sum()) for h in HORIZONS})
print("last signal day with a label:", {h: str(dev.loc[dev[f'fwd_{h}'].notna(), 'date'].max().date())
                                        for h in HORIZONS})
