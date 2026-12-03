# PredictionWork: fair value and market making on thin prediction markets

Research code for **Polymarket** binary prediction markets. It asks three questions:

1. **What is a market worth** when its order book is thin and the spread is tens of cents wide?
2. **How should a market maker quote it**, given informed traders, inventory risk and limited capital?
3. **Does it work?** It answers this by paper-trading against real books and real trades, then scoring the results.

> **No real orders are ever placed.** Every trading component is a simulation: fills are
> inferred from real trades that printed on Polymarket while our virtual quotes were resting.

The full methodology, with equations and the literature behind each step, is in
**[Literature/METHODOLOGY.md](Literature/METHODOLOGY.md)**.

---

## How the pieces fit

```
  Polymarket APIs ─┐                                   ┌─► TipWindows: event windows for ML
  HuggingFace data ┴─► DataPipeline ──► data/ml/ ──────┘
                            │
                            ▼  live books + trades
                       FairMV  ── fair value ± uncertainty
                            │
                            ▼
                    Trading/MarketMaker ── bid/ask prices and sizes
                            │
                            ▼
                    PaperTrades ── simulated fills ──► report: PnL, markouts, forecast skill
```

## Repository layout

| folder | what it does | start here |
|---|---|---|
| [`DataPipeline/`](DataPipeline/README.md) | Download, record and clean Polymarket data into ML-ready Parquet; cut "tipping point" windows. | `FetchHistory.py`, `BuildML.py` |
| [`FairMV/`](FairMV/README.md) | Fair-value engine for thin books: book, trades, linked markets and your own views fused by precision in log-odds, robust to outliers, Kalman-smoothed. | `py -m FairMV demo` |
| [`Trading/`](Trading/README.md) | Market-making model (Glosten–Milgrom, Avellaneda–Stoikov, fractional Kelly) and a scanner that finds wide-spread markets and calibrates the model to each. | `MarketMaker.py --demo` |
| [`PaperTrades/`](PaperTrades/README.md) | Event-driven paper exchange with queue-position modelling, run live (websocket) or as a backtest on recorded data, plus evaluation reports. | `paper.py live --observe` |
| [`Literature/`](Literature/README.md) | Methodology write-up and BibTeX references. | `METHODOLOGY.md` |
| [`scripts/`](scripts/watchdog.ps1) | `watchdog.ps1`: Windows scheduled-task helper that keeps long-running recorders alive. | |
| `data/` | Generated data, **not committed** (about 1.6 GB). See [DataPipeline/README.md](DataPipeline/README.md). | |

## Setup

Python 3.11+ (developed on 3.13 on Windows; on macOS/Linux use `python` where these docs say `py`).

```bash
pip install -r requirements.txt
py -m pytest FairMV/tests -q        # offline tests, about 10 s
```

All data comes from Polymarket's public APIs (Gamma, CLOB, Data API). No API keys are needed.
Run every command from the repository root. Scripts resolve `data/` relative to the repository,
not the current directory.

## Quick start

```bash
# 1. data
py DataPipeline/FetchHistory.py all                    # bulk history       -> data/history/
py DataPipeline/FetchData.py --top 50 --interval 5     # live book recorder -> data/snapshots, data/levels
py DataPipeline/BuildML.py                             # clean ML tables    -> data/ml/
py DataPipeline/TipWindows.py                          # tipping-point windows -> data/ml/tips.*

# 2. fair value and quoting
py -m FairMV demo                                      # offline: plain mid vs the model on thin books
py -m FairMV show <market-slug>                        # live fair value with a full breakdown
py Trading/MarketMaker.py --demo                       # example quotes at three inventory levels
py Trading/MarketMaker.py --simulate                   # Monte Carlo: model vs naive quoting

# 3. paper trading and evaluation
py Trading/Scalper.py scan                             # rank low-volume, wide-spread markets
py PaperTrades/paper.py live --from-scan 6 --duration 3600
py PaperTrades/paper.py report                         # PnL, markouts, fill rates, which estimate was right
```

Every script's module docstring documents its full options, output schema and maths.

## Main findings so far

- On thin books the plain mid is a poor fair value: dust orders at the touch set it. Weighting
  the book by the width of its spread lets trades and related markets take over (see `FairMV`).
- How much extra flow tighter quotes attract (`k`) **cannot be identified from trades alone**.
  Paper runs showed that optimistic extrapolation over-predicted fills by about 25×, so the
  default now assumes no extra flow (`--flow-cap 1`).
- Markouts (price moves after our fills) are the honest test of adverse selection. Use
  `PaperTrades/markouts.py` across runs.

See [Literature/METHODOLOGY.md §12](Literature/METHODOLOGY.md#12-assumptions-and-limitations) for the open assumptions.

## Disclaimer

Research code for educational purposes. Nothing here is financial advice.
