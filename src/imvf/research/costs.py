"""Indian cash-equity (delivery) trading costs, per side, as a fraction of traded value.

Statutory and broker costs: securities transaction tax 0.10%, exchange/SEBI/stamp
about 0.02%, brokerage 0.01%. Half-spread and market impact depend on liquidity
(the stock's tercile of 60-day median traded value within the day's universe).
Scenarios scale the whole cost; the break-even cost is reported separately.
"""
STATUTORY = 0.0010 + 0.0002 + 0.0001
IMPACT = {"high": 0.0005, "mid": 0.0015, "low": 0.0040}
SCENARIOS = {"half": 0.5, "base": 1.0, "double": 2.0}


def cost_per_side(liq_bucket: str, scenario: str = "base") -> float:
    return (STATUTORY + IMPACT[liq_bucket]) * SCENARIOS[scenario]
