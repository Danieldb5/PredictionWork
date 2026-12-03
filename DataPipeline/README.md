# DataPipeline: collecting and preparing the data

Scripts that download, record and clean Polymarket data. Everything is written to `data/` in the
repository root as Parquet. `data/` is not committed (about 1.6 GB), so these scripts are how you
rebuild it.

| script | what it does | output |
|---|---|---|
| [`FetchHistory.py`](FetchHistory.py) | Bulk download of what already exists: every live market plus the N largest resolved ones (Gamma), one order-book snapshot per token, hourly and minute price history, and recent trades. Resumable; retries rate limits. | `data/history/` |
| [`FetchData.py`](FetchData.py) | Live order-book **recorder**. Polls chosen, top or all markets at a fixed interval and stores full-depth books. Each snapshot also gets a book-only fair value from FairMV. | `data/snapshots/`, `data/levels/`, `data/markets.parquet` |
| [`BuildML.py`](BuildML.py) | Cleans the raw downloads and the HuggingFace crypto dataset into typed, deduplicated, leakage-checked tables. | `data/ml/` |
| [`TipWindows.py`](TipWindows.py) | Finds "tipping points" (sudden, lasting re-pricings) in the crypto 5m/15m markets and cuts a fixed window of 50 features around each. | `data/ml/tips.parquet`, `.npy` with shape `(n_tips, 120, 50)` |

```bash
py DataPipeline/FetchHistory.py all --closed 20000     # resumable; reruns fetch only what is missing
py DataPipeline/FetchData.py --top 50 --interval 5     # Ctrl+C to stop; buffered rows are flushed
py DataPipeline/FetchData.py --vol-band 100 1000 --sample 100 --out data/lowvol   # a thin-market panel
py DataPipeline/BuildML.py                             # about 15 min; or a subset: BuildML.py trades resolved
py DataPipeline/TipWindows.py --theta 0.3
```

The external dataset [BrockMisner/polymarket-crypto-5m-15m](https://huggingface.co/datasets/BrockMisner/polymarket-crypto-5m-15m)
(MIT) is expected at `data/external/hf_crypto_5m15m/`.

## Conventions in `data/ml/`

- Timestamps are `datetime64[ns, UTC]`. Prices are probabilities in (0, 1).
- `side = +1` when the taker **bought** that token, `-1` when they sold.
- A market (`condition_id`) has two tokens. `outcome_index` 0 is YES, Up or the first-named outcome.
  Columns starting `yes_*` / `up_*` are in terms of token 0.

## Tables

| table | rows (Nov 2026) | contents |
|---|---|---|
| `markets.parquet` | 323k tokens | every live market plus the 10k largest resolved; 49 columns. `label` is 1/0 for resolved tokens, NaN for void, 50/50 and live markets |
| `prices_hourly/` | 51M | `token_id, ts, p, fidelity_min`; 60-min bars (720-min for old resolved markets) |
| `prices_minute/` | 26M | last 14 days at 1-min resolution for 2,000 live markets spanning the volume range |
| `trades/` | about 30M | the most recent ≤1,000 trades per market |
| `book_snapshots.parquet` | 246k | one full book per live token, with depth, imbalance and the top 10 levels |
| `resolved_panel.parquet` | 1.1M | **ready-to-train** calibration panel: one row per (resolved market, bar) strictly before close, with log-odds, changes, realised vol and `label` |
| `crypto/markets.parquet` | 17k | BTC/ETH/SOL/XRP 5m/15m up/down markets with labels |
| `crypto/trades/` | 23M | trades, one file per day |
| `crypto/panel_1m.parquet` | 130k | **ready-to-train** per-minute panel; every feature uses only data available by `ts` |

The large tables do not fit in pandas in one go. Pass `filters=` / `columns=` to `pd.read_parquet`,
or scan them lazily with `pyarrow.dataset` or polars:

```python
import pandas as pd
one = pd.read_parquet("data/ml/prices_hourly", filters=[("token_id", "==", tok)])
```

## Cleaning applied

- Strings converted to numbers and booleans; three timestamp formats unified to UTC.
- Duplicate prices and duplicate trade fills removed. Prices outside (0, 1), non-positive sizes
  and bad timestamps dropped.
- NO-token rows where the API reported the YES bid/ask are flipped to the NO token's own terms.
- Labels like 0.9999999 rounded to 1. Void and 50/50 resolutions become NaN, not 0.5.
- **Leakage check:** no panel row has `ts ≥ close`.
- Trader profile text dropped; wallet addresses kept.

## Read before modelling

1. **The HuggingFace order books are broken.** They store the 10 levels *furthest* from the
   touch, so their best bid/ask are wrong (88% of trades print inside the recorded spread). Only
   the trades are used for prices.
2. **The resolved markets are selected by volume.** They over-represent liquid politics,
   sports and crypto markets, so a model calibrated on them may be overconfident on thin ones.
3. **Rows are not independent.** Split train and test **by market or event, and by time**,
   never by random row.
4. **Trade history is truncated** to 1,000 per market. That is complete for thin markets but
   only reaches back hours to days for liquid ones.
5. `book_snapshots` is a single moment. For book dynamics, run `FetchData.py`.
