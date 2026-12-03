"""
paper.py - Polymarket paper trading: real-time and backtest, same engine.

Watches the order book and the real trades ("purchases") of chosen markets,
values each market with FairMV, quotes with MarketMaker, simulates our fills
against the real trade tape / book (see sim.py), and scores which price
estimate the subsequent trades proved right (see analysis.py).
No real orders are ever sent.

  # real time (websocket), quote the top 6 markets of the last Scalper scan, 1 hour
  py PaperTrades/paper.py live --from-scan 6 --duration 3600

  # real time, specific markets, only record + score fair values (no quoting)
  py PaperTrades/paper.py live --slug some-market-slug other-slug --observe

  # REST polling instead of the websocket
  py PaperTrades/paper.py live --slug some-market-slug --poll --interval 10

  # backtest on recorded books (DataPipeline/FetchData.py output in data/, or a previous live run)
  py PaperTrades/paper.py backtest
  py PaperTrades/paper.py backtest --data PaperTrades/runs/live_20261124T200000Z --k 10 --flow-cap 2
  py PaperTrades/paper.py backtest --slug some-market-slug --start "2026-11-24 17:30" --end "2026-11-24 19:30"

  # what happened / what was right
  py PaperTrades/paper.py report                 # latest run
  py PaperTrades/paper.py report PaperTrades/runs/<run> --horizon all
  py PaperTrades/paper.py runs                   # list runs

Every run writes PaperTrades/runs/<mode>_<UTC time>/:
  config.json  summary.json  report.txt
  fills.parquet        each simulated fill (kind, price, size, fv, inventory, queue)
  quotes.parquet       each re-quote (fv, our bid/ask/size, market bid/ask, expected fills & $/h)
  predictions.parquet  each fair-value evaluation with all FairMV components
  trades.parquet       every real trade seen, in the quoted token's terms
  snapshots/ levels/   (live only) recorded books in FetchData format -> replayable:
                       `py PaperTrades/paper.py backtest --data PaperTrades/runs/<live run>`
"""
from __future__ import annotations

import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import pandas as pd                     # noqa: E402

import analysis                         # noqa: E402
import sources                          # noqa: E402
from sim import ROOT, Runner, log       # noqa: E402

RUNS = os.path.join(HERE, "runs")


def run_dir(a, mode: str) -> str:
    name = a.name or f"{mode}_{pd.Timestamp.now(tz='UTC'):%Y%m%dT%H%M%SZ}"
    return os.path.join(RUNS, name)


def finish(R: Runner, a) -> None:
    summ = R.finish()
    print()
    for m in summ["markets"]:
        print(f"  {m['slug'][:58]:<58} q {m['inventory']:+8.0f}  cash {m['cash']:+9.2f}  "
              f"fv {m['fv']:.3f}  PnL {m['pnl']:+8.2f} (mid {m['pnl_mid']:+8.2f})  fills {m['fills']}")
    print(f"  TOTAL PnL ${summ['total_pnl']:+.2f} at fair value, ${summ['total_pnl_mid']:+.2f} at mid\n")
    print(analysis.report(R.out, a.every, a.horizon))


def keep_awake() -> None:
    """Windows: stop idle sleep / Modern Standby while this process runs (released on exit).
    Closing the lid or pressing the power button still sleeps the machine."""
    if os.name != "nt":
        return
    import ctypes
    ES_CONTINUOUS, ES_SYSTEM_REQUIRED, ES_DISPLAY_REQUIRED = 0x80000000, 0x00000001, 0x00000002
    # display too: on Modern Standby machines, screen-off is what triggers standby
    ok = ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED | ES_DISPLAY_REQUIRED)
    log("keep-awake: on (don't close the lid)" if ok else "! keep-awake: SetThreadExecutionState failed")


def cmd_live(a) -> None:
    if not a.allow_sleep:
        keep_awake()
    markets = sources.resolve_targets(a)
    log(f"{len(markets)} markets; loading books + trade history")
    sources.prepare_live(a, markets)
    if not markets:
        raise SystemExit("no tradeable markets left")
    R = Runner(a, markets, run_dir(a, "live"), "live", live=True)
    log(f"run dir: {R.out}")
    log(("observing only (no paper orders)" if a.observe else "paper quoting") +
        f" via {'REST polling' if a.poll else 'websocket'}  (Ctrl+C to stop)")
    try:
        (sources.live_poll if a.poll else sources.live_ws)(a, R)
    finally:
        finish(R, a)


def cmd_backtest(a) -> None:
    out = run_dir(a, "backtest")
    R = sources.replay(a, out)
    finish(R, a)


def cmd_report(a) -> None:
    run = a.run or analysis.latest_run(RUNS)
    if not os.path.isabs(run) and not os.path.exists(run):
        run = os.path.join(RUNS, run)
    print(analysis.report(run, a.every, a.horizon))


def cmd_runs(_a) -> None:
    import json
    if not os.path.isdir(RUNS):
        print("no runs yet")
        return
    for d in sorted(os.listdir(RUNS)):
        p = os.path.join(RUNS, d, "summary.json")
        s = json.load(open(p)) if os.path.exists(p) else {}
        fills = sum(m.get("fills", 0) for m in s.get("markets", []))
        print(f"  {d:<34} {s.get('mode', '?'):<9} markets {len(s.get('markets', [])):>3}  "
              f"fills {fills:>4}  PnL {s.get('total_pnl', float('nan')):+9.2f}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        g = p.add_argument_group("markets")
        g.add_argument("--slug", nargs="*", help="market slugs (append :No to quote the NO token)")
        g.add_argument("--token", nargs="*", help="token ids")
        g.add_argument("--name", help="run directory name (default <mode>_<time>)")
        g = p.add_argument_group("strategy (MarketMaker + calibration, as Scalper.py)")
        g.add_argument("--observe", action="store_true", help="no paper orders: record + score fair values only")
        g.add_argument("--k", type=float, default=30.0)
        g.add_argument("--flow-cap", type=float, default=1.0,
                       help="flow multiple from quoting tighter than the market (1 = none)")
        g.add_argument("--rate-window", type=float, default=48.0, help="hours of trades for trade rates")
        g.add_argument("--min-level-age", type=float, default=10.0,
                       help="book levels younger than this (s) are ignored by the fair value (anti-flicker)")
        g.add_argument("--mu-floor", type=float, default=0.10)
        g.add_argument("--min-trades", type=int, default=20, help="fewer trades in --window -> observe only")
        g.add_argument("--window", type=float, default=168.0, help="calibration window, hours")
        g.add_argument("--max-trades", type=int, default=2000, help="trade history to download per market")
        g.add_argument("--bankroll", type=float, default=1000.0)
        g.add_argument("--kelly", type=float, default=0.25)
        g.add_argument("--tau", type=float, default=4.0)
        g.add_argument("--max-position", type=float, default=500.0)
        g.add_argument("--min-size", type=float, default=5.0)
        g.add_argument("--allow-behind", action="store_true", help="allow quotes behind the market's best")
        g.add_argument("--requote", type=float, default=2.0, help="min seconds between re-quotes per market")
        g = p.add_argument_group("fill simulation")
        g.add_argument("--latency", type=float, default=1.0, help="seconds before a new order is live")
        g.add_argument("--queue", choices=["prorata", "conservative", "optimistic"], default="prorata")
        g.add_argument("--cross", choices=["off", "once", "on"], default="off",
                       help="count book orders crossing our quote as fills (off: real trades only)")
        g.add_argument("--fee-bps", type=float, default=0.0, help="fee on our fill notional")
        g.add_argument("--late-s", type=float, default=5.0, help="trades older than this vs the clock never fill")
        g = p.add_argument_group("fair value")
        g.add_argument("--fv-user-dir", default=None, help="FairMV user dir (views, links, feeds)")
        g.add_argument("--no-links", action="store_true")
        g.add_argument("--no-feeds", action="store_true")
        g = p.add_argument_group("report")
        g.add_argument("--every", type=float, default=60.0, help="score one prediction per market per N s")
        g.add_argument("--horizon", choices=list(analysis.HORIZONS) + ["all"], default="30m")

    p = sub.add_parser("live", help="real-time paper trading (websocket or polling)")
    common(p)
    p.add_argument("--from-scan", type=int, default=0, help="top N markets of the last Scalper scan")
    p.add_argument("--scan-dir", default=os.path.join(ROOT, "data"))
    p.add_argument("--poll", action="store_true", help="REST polling instead of the websocket")
    p.add_argument("--interval", type=float, default=10.0, help="poll interval, s")
    p.add_argument("--duration", type=float, default=0, help="seconds (0 = until Ctrl+C)")
    p.add_argument("--record-every", type=float, default=5.0, help="record a book snapshot every N s")
    p.add_argument("--status-every", type=float, default=60.0)
    p.add_argument("--flush", type=float, default=120.0, help="write parquet every N s")
    p.add_argument("--allow-sleep", action="store_true", help="don't keep Windows awake during the run")
    p.set_defaults(func=cmd_live)

    p = sub.add_parser("backtest", help="replay recorded books + real trades")
    common(p)
    p.add_argument("--data", nargs="*", help=f"recorded roots (default {os.path.join(ROOT, 'data')})")
    p.add_argument("--trades-files", nargs="*",
                   default=[os.path.join(ROOT, "data", "trades.parquet"), os.path.join(RUNS, "*", "trades.parquet"),
                            os.path.join(RUNS, "*", "history.parquet")])
    p.add_argument("--start", help="UTC start, e.g. '2026-11-24 17:30'")
    p.add_argument("--end", help="UTC end")
    p.add_argument("--offline", action="store_true", help="no API calls: local trades + recorded metadata only")
    p.set_defaults(func=cmd_backtest, from_scan=0, requote=0.0)

    p = sub.add_parser("report", help="PnL, fills, markouts, estimator accuracy")
    p.add_argument("run", nargs="?")
    p.add_argument("--every", type=float, default=60.0)
    p.add_argument("--horizon", choices=list(analysis.HORIZONS) + ["all"], default="30m")
    p.set_defaults(func=cmd_report)

    p = sub.add_parser("runs", help="list runs")
    p.set_defaults(func=cmd_runs)

    a = ap.parse_args()
    a.func(a)


if __name__ == "__main__":
    main()
