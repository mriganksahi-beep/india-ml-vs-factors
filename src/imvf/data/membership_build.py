"""Turn parsed announcements plus dated official lists into one consistent events file.

Inputs, all public:
* events parsed from NSE Indices press releases (candidate_events.csv);
* official Nifty 500 constituent lists on known dates (archived copies, plus
  today's list as the final anchor) - "checkpoints".

Method. Walk backwards from the newest checkpoint. Between two checkpoints
(a, b], start from the official list at b and undo the announced events in
(a, b]. At a, the result is compared with the official list at a:

* an announced event that contradicts the walk (e.g. an inclusion of a stock
  that is not a member after it) is dropped and logged;
* a stock the walk has at a but the official list does not was included in
  (a, b] by an announcement we do not have; one the official list has but the
  walk does not was excluded. Each gets an *inferred* event, dated
    - exclusion: the day after the stock's last trade, if it stopped trading
      in (a, b]; otherwise the first semi-annual rebalance in (a, b];
    - inclusion: the first semi-annual rebalance on or after both a and the
      stock's first trade, inside (a, b];
  and flagged with the reason, so its dating error is bounded by the gap
  between the two lists and visible to anyone reading the file.

The walk then restarts from the official list at a, so one missing
announcement cannot leak into earlier years. Before the oldest checkpoint
only announced events are used.

Semi-annual reviews take effect on the last trading day of March and of
September ("effective from March 28, 2024 (close of March 27, 2024)").
"""
from __future__ import annotations

import pandas as pd


def rebalance_dates(sessions: pd.DatetimeIndex) -> list[pd.Timestamp]:
    """Last trading day of each March and September."""
    s = pd.Series(sessions, index=sessions)
    s = s[s.dt.month.isin([3, 9])]
    return sorted(s.groupby([s.dt.year, s.dt.month]).max().tolist())


def reconcile(events: pd.DataFrame, checkpoints: dict[pd.Timestamp, set[str]],
              sessions: pd.DatetimeIndex, first_trade: dict[str, pd.Timestamp],
              last_trade: dict[str, pd.Timestamp]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (events consistent with every checkpoint, log of dropped and inferred events).

    ``events``: columns effective_date (Timestamp), symbol (stable id), action,
    announcement_date, source_url, note. ``checkpoints``: date -> set of stable ids.
    """
    sessions = pd.DatetimeIndex(sorted(sessions))
    rebal = rebalance_dates(sessions)
    cps = sorted(checkpoints)
    ev = events.sort_values(["effective_date", "announcement_date"]).reset_index(drop=True)
    kept, log = [], []

    def next_session_after(day):
        i = sessions.searchsorted(day, side="right")
        return sessions[i] if i < len(sessions) else None

    # Segments (a, b] between consecutive checkpoints, newest first; then (-inf, oldest].
    bounds = list(zip([None] + cps[:-1], cps))[::-1]
    for a, b in bounds:
        state = set(checkpoints[b])
        seg = ev[(ev["effective_date"] <= b) & ((ev["effective_date"] > a) if a is not None else True)]
        for eff, day in sorted(seg.groupby("effective_date"), key=lambda kv: kv[0], reverse=True):
            for r in day.itertuples(index=False):
                if r.action == "include":
                    ok = r.symbol in state
                    if ok:
                        state.discard(r.symbol)
                else:
                    ok = r.symbol not in state
                    if ok:
                        state.add(r.symbol)
                if ok:
                    kept.append(r._asdict())
                else:
                    log.append({"kind": "dropped", "effective_date": eff, "symbol": r.symbol,
                                "action": r.action, "source_url": r.source_url,
                                "reason": ("included but not a member after" if r.action == "include"
                                           else "excluded but still a member after")})
        if a is None:
            break
        official = checkpoints[a]
        rebal_in = [d for d in rebal if a < d <= b]
        dropped_here = {(x["symbol"], x["action"]): x["effective_date"] for x in log
                        if x["kind"] == "dropped" and a < x["effective_date"] <= b}
        for sym in sorted(state - official):       # included in (a, b] without an announcement
            ft = first_trade.get(sym)
            cands = [d for d in rebal_in if ft is None or d >= ft]
            if (sym, "include") in dropped_here:
                eff, how = dropped_here[(sym, "include")], "date of a dropped announcement"
            else:
                eff = cands[0] if cands else (next_session_after(max(a, ft)) if ft is not None and ft > a
                                              else next_session_after(a))
                how = "first rebalance after listing"
            reason = f"in official list {b.date()} but not {a.date()}, no announcement found ({how})"
            kept.append({"effective_date": eff, "symbol": sym, "action": "include",
                         "announcement_date": "", "source_url": f"official lists {a.date()} / {b.date()}",
                         "note": "inferred: " + reason})
            log.append({"kind": "inferred", "effective_date": eff, "symbol": sym, "action": "include",
                        "source_url": "", "reason": reason})
        for sym in sorted(official - state):       # excluded in (a, b] without an announcement
            lt = last_trade.get(sym)
            if (sym, "exclude") in dropped_here:
                eff, how = dropped_here[(sym, "exclude")], "date of a dropped announcement"
            elif lt is not None and a < lt < b:
                eff, how = next_session_after(lt), "day after last trade"
            else:
                eff, how = (rebal_in[0] if rebal_in else next_session_after(a)), "first rebalance"
            reason = f"in official list {a.date()} but not {b.date()}, no announcement found ({how})"
            kept.append({"effective_date": eff, "symbol": sym, "action": "exclude",
                         "announcement_date": "", "source_url": f"official lists {a.date()} / {b.date()}",
                         "note": "inferred: " + reason})
            log.append({"kind": "inferred", "effective_date": eff, "symbol": sym, "action": "exclude",
                        "source_url": "", "reason": reason})

    out = pd.DataFrame(kept)
    out = out[["effective_date", "symbol", "action", "announcement_date", "source_url", "note"]]
    out = out.sort_values(["effective_date", "symbol"]).reset_index(drop=True)
    return out, pd.DataFrame(log, columns=["kind", "effective_date", "symbol", "action", "source_url", "reason"])
