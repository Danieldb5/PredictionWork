# PaperTrades: simulated market making against the real market

An event-driven **paper exchange**. It watches real Polymarket order books and trades, values
each market with [FairMV](../FairMV/README.md), quotes with [MarketMaker](../Trading/README.md),
and simulates which of our virtual orders would have been filled. **No real orders are sent.**

The same code runs **live** (websocket or REST polling) and as a **backtest** (replaying recorded
books and trades). A live run records its own books, so it can be replayed exactly later.

| file | role |
|---|---|
| [`paper.py`](paper.py) | command-line entry point: `live`, `backtest`, `report`, `runs` |
| [`sim.py`](sim.py) | the paper exchange (fills, queue position, latency) and the quoting strategy |
| [`sources.py`](sources.py) | event sources: live websocket, REST polling, recorded-data replay |
| [`analysis.py`](analysis.py) | the run report: PnL, fills, markouts, fill rates, forecast skill, interval coverage |
| [`markouts.py`](markouts.py) | markout analysis across several live runs, including settlement markouts once markets resolve |
| `markets/` | market lists used for runs (`*_slugs.txt`) |
| `runs/` | run outputs, **not committed** (one folder per run) |

## Usage

```bash
# live, observe only: record and score fair values without quoting
py PaperTrades/paper.py live --slug <market-slug> <other-slug> --observe

# live paper trading on the top 6 markets of the last scan, for one hour
py Trading/Scalper.py scan
py PaperTrades/paper.py live --from-scan 6 --duration 3600

# replay a previous live run (or FetchData recordings in data/) as a backtest
py PaperTrades/paper.py backtest --data PaperTrades/runs/<run> --k 10 --flow-cap 2

# results
py PaperTrades/paper.py report                       # latest run
py PaperTrades/paper.py report PaperTrades/runs/<run> --horizon all
py PaperTrades/markouts.py                           # markouts across all live_* runs
```

Each run writes `PaperTrades/runs/<name>/` containing `config.json`, `summary.json`, `report.txt`
and Parquet files of `fills`, `quotes`, `predictions` (every fair-value evaluation with its
components) and `trades` (every real trade seen), plus the recorded `snapshots/` and `levels/`.

## How fills are simulated

Our orders go live `--latency` seconds (default 1) after placement. An order fills when:

- **trade-through:** a real taker trade prints *through* our price, so we would have been hit first;
- **at-level:** a trade prints *at* our price, after the queue that was ahead of us has traded;
- **cross** (`--cross`, off by default): the book shows orders crossing ours. This is unreliable,
  because most are bots' quotes that blink in and out.

The queue ahead of us shrinks with trades at our level and, in the default `--queue prorata`
mode, with a proportional share of cancellations. `conservative` and `optimistic` bracket the
true answer. Book levels younger than `--min-level-age` seconds are ignored by the fair value,
so flickering bot quotes do not drag our quotes around.

## What the report tells you

| measure | question it answers |
|---|---|
| PnL (marked to fair value and to mid) | did we make money? |
| **Markouts** at 1m / 5m / 30m / 2h | did the price move against us after we traded (adverse selection)? |
| Fill-rate ratio (realised / expected) | is the order-flow model too optimistic? |
| Forecast skill vs the mid | which price estimate best predicted the next trades? |
| 80% interval coverage | is FairMV's stated uncertainty honest? |

Methodology: [Literature/METHODOLOGY.md §9–10](../Literature/METHODOLOGY.md#9-paper-trading-simulator).
