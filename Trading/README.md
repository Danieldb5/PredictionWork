# Trading: the market-making model and the market scanner

| script | what it does |
|---|---|
| [`MarketMaker.py`](MarketMaker.py) | Turns a fair value, the current inventory and order-flow parameters into a recommended bid and ask (price **and** size). Includes a Monte Carlo simulator. |
| [`Scalper.py`](Scalper.py) | Scans Polymarket for low-volume, wide-spread markets, calibrates the market maker to each from its own trade history, ranks them by expected $/h, and can paper-trade them (simple polling version; see [`PaperTrades/`](../PaperTrades/README.md) for the full simulator). |

```bash
py Trading/MarketMaker.py --demo                  # example quotes at three inventory levels
py Trading/MarketMaker.py --simulate              # Monte Carlo: model vs naive one-tick quoting
py Trading/MarketMaker.py --slug <market-slug>    # live recommended quotes

py Trading/Scalper.py scan                        # rank candidates -> data/scan_*.parquet
py Trading/Scalper.py download --n 10             # trade history + a book snapshot of the top 10
py Trading/Scalper.py scalp --n 5 --interval 15 --duration 3600 --bankroll 1000
py Trading/Scalper.py report
```

## The model in one page

Prices are in $ per share; a share pays $1 if YES.

| step | idea | source |
|---|---|---|
| Order flow | Noise traders arrive at `A·e^(−k·d)` per hour when we quote `d` from fair value. Informed traders know about a move `M ~ Exp(J)` and trade only if `M > d`, taking all our size. | Avellaneda & Stoikov (2008), Glosten & Milgrom (1985) |
| Expected profit | `Π(d, N) = λ_U(d)·m·(1 − e^(−N/m))·d − (λ_I/2)·e^(−d/J)·N·J`, i.e. profit from noise minus loss to informed traders. | |
| Size | `N_flow = m·ln(λ_U·d / (λ_I·J))`: information, not appetite, limits size. | |
| Price | Maximise `Π` on the tick grid. A side with no positive edge is not quoted. | |
| Risk cap | Fractional Kelly / Merton: `N_Kelly = c_K·W·edge / (σ²·τ)`, with `c_K = 0.25`. | Kelly (1956), Merton (1969) |
| Inventory | Quote around the reservation price `r = p − q·γ·σ²·τ`, with `γ = 1/(c_K·W)` (the same risk aversion as Kelly). | Ho & Stoll (1981), Avellaneda & Stoikov (2008) |

**Calibration (Scalper).** Trade rates, mean size, permanent impact (each trade versus the next
same-side trade an hour later), the informed share `μ` and the move size `J` are all estimated
from the market's own trades. The flow slope `k` **cannot** be identified from trades alone. It
is capped with `--flow-cap` (default 1: assume no extra flow from tighter quotes), because paper
runs showed that optimistic values over-predicted fills by about 25×.

Full derivation: [Literature/METHODOLOGY.md §6–8](../Literature/METHODOLOGY.md#6-market-making-model).
