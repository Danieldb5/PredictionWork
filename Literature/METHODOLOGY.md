# Methodology and Literature

**Project:** research tooling for Polymarket prediction markets: data collection, fair-value
estimation on thin order books, market-making maths, and paper trading.

This document explains each method used in the code, why it was chosen, and the
literature it comes from. Citations in square brackets, e.g. [GM85], refer to the
[reference list](#references) at the end. The same entries are in
[`references.bib`](references.bib) for use in LaTeX.

> No real orders are placed anywhere in this project. All trading is simulated against
> real Polymarket order books and trade prints.

---

## Contents

1. [Problem setting](#1-problem-setting)
2. [Pipeline overview](#2-pipeline-overview)
3. [Data collection and preparation](#3-data-collection-and-preparation)
4. [Representing probabilities](#4-representing-probabilities)
5. [Fair value on thin books (FairMV)](#5-fair-value-on-thin-books-fairmv)
6. [Market-making model](#6-market-making-model)
7. [Calibrating the model from trade history](#7-calibrating-the-model-from-trade-history)
8. [Monte Carlo validation](#8-monte-carlo-validation)
9. [Paper-trading simulator](#9-paper-trading-simulator)
10. [Evaluation](#10-evaluation)
11. [Tipping-point windows for machine learning](#11-tipping-point-windows-for-machine-learning)
12. [Assumptions and limitations](#12-assumptions-and-limitations)
13. [Method-to-code-to-literature map](#13-method-to-code-to-literature-map)
14. [References](#references)

---

## 1. Problem setting

A Polymarket binary market has two outcome tokens (YES/NO). Each pays \$1 if its outcome
happens, so a price $p \in (0,1)$ can be read as a probability [WZ04, WZ06, Arr08].
Buying NO at $x$ is equivalent to selling YES at $1-x$. The project always works in one
token's terms and mirrors the other.

Most of the roughly 150,000 live markets are **thin**: few trades a day, and books whose
best quotes are small "dust" orders with spreads of tens of cents. Standard
microstructure tools assume the opposite: a tight, deep book, where the mid or the
microprice is a good estimate of value [Sto18, Gou13]. The project has three aims:

1. **Estimate fair value with honest uncertainty** when the book says little.
2. **Choose market-making quotes and sizes** that are profitable after adverse selection
   and inventory risk.
3. **Test both against reality** by simulated (paper) trading on live and recorded data.

Thin, infrequently traded markets are also where informed trading matters most relative to
noise trading [EKOP96]. This motivates the explicit adverse-selection modelling below.

---

## 2. Pipeline overview

```
 Polymarket APIs (Gamma, CLOB, Data API, websocket)     HuggingFace crypto 5m/15m dataset
          │                                                       │
   FetchHistory.py (bulk)   FetchData.py (live books)             │
          └──────────────┬──────────────┘                         │
                    BuildML.py  ── clean, typed, leakage-checked ─┘──► data/ml/
                         │                                           │
                         │                                    TipWindows.py
                         ▼                                    (n_tips, 120, 50) tensor
                 FairMV (fair value + sd)
                         │
                 MarketMaker.py (quotes, sizes)
                         │
         Scalper.py / PaperTrades (paper exchange, live or replay)
                         │
                 analysis.py (PnL, markouts, fill rates, forecast skill, coverage)
```

---

## 3. Data collection and preparation

**Code:** [`FetchHistory.py`](../DataPipeline/FetchHistory.py), [`FetchData.py`](../DataPipeline/FetchData.py),
[`BuildML.py`](../DataPipeline/BuildML.py), [`DataPipeline/README.md`](../DataPipeline/README.md)

### 3.1 Sources

| source | content |
|---|---|
| Gamma API | market metadata (questions, events, neg-risk flag, end dates, volume, resolutions) |
| CLOB API | full-depth order books, price history (`/prices-history`) |
| Data API | trade prints (price, size, taker side, wallet, tx hash) |
| CLOB websocket | live book diffs and trade prints (paper trading) |
| HuggingFace `BrockMisner/polymarket-crypto-5m-15m` (MIT) | 23M trades on BTC/ETH/SOL/XRP 5- and 15-minute up/down markets [HF26] |

`FetchData.py` records the full book of chosen markets at a fixed interval. It stores both
a wide snapshot table with derived features (mid, logit-mid, microprice, depth at 1/5/10c,
VWAP to trade 100/1000 shares) and a long, lossless table with one row per price level.
`FetchHistory.py` downloads what already exists. It is resumable and retries on HTTP 429.

### 3.2 Cleaning

`BuildML.py` produces `data/ml/` with these conventions: UTC nanosecond timestamps,
prices in (0, 1), `side = +1` when the taker bought, and token 0 as the reference outcome.
The cleaning steps are:

- type coercion of numbers, booleans and three timestamp formats;
- deduplication of (token, ts) prices and of trade fills (keyed on tx hash, token, side,
  price, size, wallet);
- removal of out-of-range prices, non-positive sizes and bad timestamps;
- fixing NO-token rows where the API reports the YES bid/ask (mapped to $1-\text{ask}$, $1-\text{bid}$);
- labels rounded to 0/1, with 50/50 and void resolutions set to missing rather than 0.5;
- trader profile text dropped (privacy); wallet addresses kept.

### 3.3 Leakage and evaluation design

The resolved-market panel (`resolved_panel.parquet`) keeps only price bars **strictly
before market close**, and this is checked programmatically. Features are log-odds,
log-odds changes over 1 and 4 bars, and 24-bar realised volatility. The crypto panel uses
only information available by the end of each minute.

Rows from the same market, and legs of the same event, are not independent. Train/test
splits must therefore be made **by market or event and by time**, never by random row.
This follows the leakage literature [Kau12] and purged, time-ordered cross-validation in
finance [LdP18]. The market's own Brier score [Bri50] is logged as the baseline any
calibration model must beat. Brier is a strictly proper scoring rule [GR07].

Known selection effect: resolved markets were sampled as the 10,000 largest by volume.
Prediction-market calibration is known to vary with liquidity and horizon [PC13], so a
model calibrated on these may be overconfident on thin markets.

---

## 4. Representing probabilities

### 4.1 Log-odds

Inside FairMV everything is done in log-odds:

$$x = \operatorname{logit}(p) = \ln\frac{p}{1-p}, \qquad p = \sigma(x) = \frac{1}{1+e^{-x}}.$$

There are three reasons for this:

1. Log-odds live on the whole real line, so Gaussian errors and inverse-variance averaging
   are reasonable there. Aggregating probability forecasts in log-odds is well supported
   [Sat14].
2. The symmetric Glosten–Milgrom spread is symmetric in log-odds (Section 5.2).
3. One cent near 0.02 is a much larger change in belief than one cent near 0.50, and
   log-odds account for that automatically.

Uncertainty is converted back to probability with the delta method [Oeh92]:
$\operatorname{sd}_p \approx p(1-p)\,\operatorname{sd}_x$.

### 4.2 Arcsine (variance-stabilising) transform

For detecting large moves ("tipping points", Section 11) the project uses

$$y(p) = 2\arcsin\sqrt{p}, \qquad \frac{dy}{dp} = \frac{1}{\sqrt{p(1-p)}},$$

the classical variance-stabilising transform for binomial proportions [Bar47, Ans48]. It
puts moves of 50→60%, 98→95% and 96→99% on a common scale ($\Delta y \approx 0.17$–$0.20$),
so a single threshold works across the whole price range.

---

## 5. Fair value on thin books (FairMV)

**Code:** [`FairMV/`](../FairMV/README.md). Every parameter is in `FVConfig` in
[`core.py`](../FairMV/core.py).

**Central idea:** every signal is an **estimate with a variance** in log-odds. The signals
are fused by precision, so a 60c spread automatically gets almost no weight, and trades,
related markets and the user's own information take over.

### 5.1 Dust filter: committed capital

A bid at $p$ for $s$ shares risks $p\,s$ dollars. An ask risks $(1-p)\,s$, because selling
YES is buying NO. This definition is symmetric under YES↔NO. The **effective touch** on
each side is the first level where cumulative committed capital reaches a threshold
(`dust_notional`, \$10). Orders in front of it are treated as dust. If a whole side is
below the threshold, it is flagged as thin and the book variance is inflated.

### 5.2 Book estimators

Four estimates of the centre are computed on the effective book and blended in log-odds.

**(a) Glosten–Milgrom logit mid [GM85].** In the sequential-trade model a competitive
dealer sets the ask to $E[V\mid\text{buy}]$ and the bid to $E[V\mid\text{sell}]$. With a
binary asset and a share $\mu$ of informed traders, the quotes are symmetric in log-odds:
$\operatorname{logit}(a) = x + L$ and $\operatorname{logit}(b) = x - L$. Inverting gives

$$p^* = \sigma\!\left(\tfrac{\operatorname{logit} a + \operatorname{logit} b}{2}\right), \qquad
\mu^* = \tanh\!\left(\tfrac{\operatorname{logit} a - \operatorname{logit} b}{4}\right).$$

$\mu^*$ is reported as a diagnostic: the informed share implied by the spread. Related
models of spreads as compensation for informed trading are [CG83] and [EKOP96].

**(b) Depth microprice, shrunk.** The microprice [Sto18] weights the two touches by the
order-flow imbalance $I$. It is derived for one-tick spreads: in a 50-tick spread, a
3000-share wall at the bid says little about *where inside the gap* the value lies. The
project uses capital within `depth_window` of the effective touch, exponentially decayed
with distance, and shrinks the imbalance toward ½:

$$I_{\text{eff}} = \tfrac12 + (I - \tfrac12)\min\!\left(1, \tfrac{\text{imbalance\_full\_ticks}}{\text{spread\_ticks}}\right).$$

**(c) Belief MLE (this project's estimator).** Each resting order is treated as a noisy,
one-sided statement of belief: a bid at $L_j$ says "value > $L_j$", an ask says
"value < $L_j$". This is in the spirit of reading market prices as aggregated beliefs
[Man06, WZ06]. The log-likelihood is logistic:

$$\ell(x) = \sum_{\text{bids}} w_j \ln \sigma\!\left(\tfrac{x-L_j}{h}\right) + \sum_{\text{asks}} w_j \ln\sigma\!\left(\tfrac{L_j-x}{h}\right),
\qquad w_j = \ln\!\left(1+\tfrac{\text{capital}_j}{\text{ref}}\right)e^{-\text{dist}_j/\text{decay}}.$$

$\ell$ is concave, so damped Newton finds the unique maximum. With a small scale $h$ (a
fraction of the log-odds half-gap), the optimum is approximately
$x \approx \text{logit-mid} + \tfrac h2 \ln(W_{\text{bid}}/W_{\text{ask}})$. Lopsided
capital therefore moves the estimate only logarithmically and by a bounded amount, so a
whale wall cannot drag the value to the opposite quote.

**(d) Impact mid.** This is the logit-mid of the VWAPs needed to trade a fixed notional
(\$50) on each side, restricted to `depth_window` from the touch. It is a finite-size
analogue of Kyle's depth [Kyl85].

### 5.3 Book uncertainty

Inside the spread the book alone cannot locate the value. The variance is therefore that
of a **uniform distribution over the effective spread** in log-odds, plus the
disagreement between the four centres:

$$v_{\text{book}} = \frac{(L_{\text{ask}} - L_{\text{bid}})^2}{12} + \sum_k \omega_k (x_k - \bar x)^2,$$

multiplied by `thin_side_var_mult` when a side is dust. A one-tick book gets a small
variance, and a 60c book gets a very large one.

### 5.4 Trade-based estimate

**Code:** [`trades.py`](../FairMV/trades.py)

In thin markets, trades carry most of the information. A plain VWAP has four problems,
and each has a fix:

1. **Bid–ask bounce** [Rol84]. Takers buy at the ask and sell at the bid. Each print is
   moved inward by a fraction $\alpha$ of the half-spread $h$:
   $L_i = \operatorname{logit}(p_i) - \text{side}_i\,\alpha h$. $\alpha=0$ is the pure
   Glosten–Milgrom view, where the trade price *is* the new expectation. $\alpha=1$ treats
   takers as pure noise, so the value is the mid. The default $\alpha=0.5$ sits between
   them. This mirrors the decomposition of the spread into adverse-selection and
   transitory components [GH88, HS97]. The uncertainty in $\alpha$ is added to the
   variance as a uniform on $[0,h]$, i.e. $h^2/12$. $h$ is the smaller of the effective
   book half-spread and the *realised* half-spread (the difference between median buy
   and median sell prices), and is capped.
2. **Staleness.** Value follows a random walk with variance $\sigma^2$ per hour, so a
   trade of age $a_i$ has error variance $v_i = v_0 + \sigma^2 a_i$. Trades share the
   path, so $\operatorname{Cov}(e_i,e_j) = \sigma^2\min(a_i,a_j)$. The variance of the
   weighted mean is computed exactly with this covariance. As a result, ten trades from
   yesterday are not ten times as informative as one.
3. **Size.** Weight $w_i \propto \sqrt{\min(\text{capital}_i, \text{cap})}/v_i$: size
   counts, with diminishing returns and a cap.
4. **Disagreeing prints.** The variance is floored at the prints' weighted empirical
   dispersion divided by $(n_{\text{eff}}-1)$.

### 5.5 Volatility

The log-odds variance per hour, $\sigma^2$, is estimated from **same-side** prints, which
removes bounce, sampled at least one hour apart. Fills in the same second by one sweeping
taker are first collapsed into a single print. The known print-noise contribution
$2\sigma_\varepsilon^2$ is subtracted from each squared change. Together these are the
sparse-sampling and noise-correction ideas from the realised-variance literature
[ZMA05, BR08]. A conjugate-style prior worth $n_0$ hours of pseudo-data is then added
[Gel13]:

$$\hat\sigma^2 = \frac{\sum \Delta L^2 + n_0\,\sigma^2_{\text{prior}}}{\sum \Delta t + n_0},$$

which stops very quiet markets from reporting zero volatility.

### 5.6 Related markets (links) and event sums

**Code:** [`links.py`](../FairMV/links.py)

A thin market is often priced better by a liquid relative. A link maps the other market's
local estimate $(x_o, v_o)$ into an estimate for this one:

| relation | mapping | variance |
|---|---|---|
| same / complement | $x = \pm x_o$ | $v_o + \text{noise}^2$ |
| linear | $x = \alpha + \beta x_o$ | $\beta^2 v_o + \text{noise}^2$ |
| move | $x = b_t + \beta x_o$, basis $b_t$ learnt online by a local-level Kalman filter | $+\operatorname{Var}(b_t)$ |
| le / ge | $p \le p_o + m$ (logical bound) | hard bound |

**Event sums.** In a mutually exclusive ("neg-risk") event exactly one leg resolves YES,
so each leg has an independent estimate from the others:
$p_i = T - \sum_{j\ne i} p_j$ with $\operatorname{Var} = \sum_j \operatorname{sd}_j^2 + \text{residual}^2$.
These coherence constraints between related contracts are the same ones that
combinatorial prediction-market designs enforce [Han03]. On Polymarket they are
implemented by the neg-risk adapter [PM].

### 5.7 User information (feeds)

**Code:** [`feeds.py`](../FairMV/feeds.py)

Users can supply views ($p$, sd), scraped tables, or plugin code. A view enters the fusion
like any other signal, and its variance grows with $\sigma^2 \times \text{age}$ so that it
fades. A **shift** is a bias correction applied after fusion. It is intended for
systematic mispricings such as the favourite–longshot bias [SW10] or the partisan and
long-horizon biases documented for prediction markets [Rot09, PC13]. Hard bounds
$[lo, hi]$ are also supported.

### 5.8 Robust fusion

**Code:** [`combine.py`](../FairMV/combine.py)

**Precision weighting.** The minimum-variance linear combination of unbiased estimates
weights each by its precision [BG69]:

$$w_i = \frac{1/v_i}{\sum_j 1/v_j}, \qquad \hat x = \sum_i w_i x_i.$$

**Correlated errors.** Signals share information: trades happened against this very book,
and a feed may read the same news as the market. The reported variance therefore assumes
equicorrelation $\rho$ (`fusion_corr`):

$$\operatorname{Var}(\hat x) = \sum_{i,j} w_i w_j c_{ij}\sqrt{v_i v_j}, \qquad c_{ii}=1,\ c_{ij}=\rho.$$

With $\rho>0$, adding similar signals stops shrinking uncertainty. This is the standard
caution for combining dependent forecasts and expert distributions [Win81, CW99].

**Outliers.** Each estimate is compared with the fusion of all the others,
$z_i^2 = (x_i - m_{-i})^2/(v_i + V_{-i})$. Its precision is then scaled by the
Student-$t$ EM weight $u_i = \min\{1, (\nu+1)/(\nu+z_i^2)\}$, iterated to convergence
[DLR77, LLT89]. At $\nu=4$, an estimate 4 sd from the rest keeps about 25% of its weight.

### 5.9 Temporal smoothing: local-level Kalman filter

**Code:** [`tracker.py`](../FairMV/tracker.py)

Without smoothing, a market maker re-quotes on every flicker and is easy to pick off. The
fused estimate $z_t$ (variance $R_t$) is filtered with a local-level (random-walk) model
[Kal60, Har89, DK12]:

$$P \leftarrow P + \sigma^2\Delta t, \quad K = \frac{P}{P+R}, \quad x \leftarrow x + K(z-x), \quad P \leftarrow \max\{(1-K)P,\ \phi R\}.$$

Two project-specific guards are added:

- the **variance floor** $\phi R$, because successive polls of an unchanged stale book are
  not independent measurements;
- a **jump reset** when $|z - x|/\sqrt{P+R} > 4$, which treats the move as news and jumps
  straight to the measurement instead of lagging it.

### 5.10 Bounds and the no-arbitrage clamp

Link/feed bounds are applied, then the result is clamped to the **actual** best bid and
ask (dust included, since one can trade against it). The unclamped value `fair_value_raw`
is kept. If it lies outside the book, taking the quote has positive expected value under
the model.

---

## 6. Market-making model

**Code:** [`MarketMaker.py`](../Trading/MarketMaker.py)

The model combines the three standard ingredients of dealer theory:

- adverse selection [GM85, CG83];
- order-arrival intensities and inventory risk [HS81, AS08, GLF13, CJP15];
- growth-optimal sizing [Kel56, Mer69, Tho06].

### 6.1 Order flow

- **Noise traders** arrive at rate $\lambda_U(d) = A e^{-kd}$ per hour when we quote at
  distance $d$ from fair value $p$. This is the Avellaneda–Stoikov exponential intensity
  [AS08]. Sizes are $X\sim\text{Exp}(m)$.
- **Informed traders** arrive at rate $\lambda_I$. Each knows of an imminent move of size
  $M\sim\text{Exp}(J)$, up or down with equal probability. They trade only if $M>d$
  (probability $e^{-d/J}$), and then take **all** our size. By memorylessness, the
  expected loss per share is $E[M-d\mid M>d] = J$. This is the "free option" a quote
  gives to informed traders [CG83].

### 6.2 Expected profit, size and price

$$\Pi(d,N) = \underbrace{\lambda_U(d)\, m\,(1-e^{-N/m})\, d}_{\text{noise profit}} \;-\; \underbrace{\tfrac{\lambda_I}{2}e^{-d/J}\, N\, J}_{\text{informed loss}}.$$

- **Flow-optimal size** ($\partial\Pi/\partial N = 0$):
  $N_{\text{flow}}(d) = m\ln\!\big(\lambda_U(d)\,d / (\lambda_I(d)\,J)\big)$, or 0 if the
  log is negative. Size is limited by information: informed traders sweep whatever is
  shown.
- **Optimal distance:** $\Pi(d, N_{\text{flow}}(d))$ is maximised on the tick grid. With
  no informed flow, $d^* = 1/k$, as in [AS08]. Informed flow pushes the quote wider. A
  side with $\max\Pi\le 0$ is not quoted.
- **Winner's curse:** $E[\text{value}\mid\text{ask lifted}] = p + \mu_{\text{vol}}(d+J)$,
  so the edge per filled share is $e = d - \mu_{\text{vol}}(d+J)$.

### 6.3 Risk: fractional Kelly / Merton

Holding $N$ shares for $\tau$ hours earns $Ne$ with variance $N^2\sigma^2\tau$. The
growth-optimal (log-utility) position is the continuous-time Kelly/Merton fraction
[Kel56, Mer69, Tho06]:

$$N_{\text{Kelly}} = c_K\,\frac{W e}{\sigma^2\tau},$$

with $c_K = 0.25$ (fractional Kelly, which trades some growth for much lower drawdown
risk). Final size is $\min(N_{\text{flow}}, N_{\text{Kelly}} \mp q, \text{max position})$.

$\sigma^2$ is the largest of three quantities:

- the measured one-hour variance;
- the jump-model variance $2\lambda_I J^2$;
- the binary floor $p(1-p)/T$.

FairMV's own uncertainty enters as $\sigma^2 \mathrel{+}= \operatorname{sd}^2/\tau$, so
the model sizes down when it does not know the value.

### 6.4 Inventory: reservation price

Following Ho–Stoll and Avellaneda–Stoikov [HS81, AS08], quotes are centred on the
reservation price

$$r = p - q\,\gamma\,\sigma^2\tau, \qquad \gamma = \frac{1}{c_K W}.$$

The risk aversion $\gamma$ is the same log-utility one as in the Kelly step, so the two
are consistent. When long, the ask is lowered and enlarged and the bid lowered and
shrunk. Quotes are kept at or inside the market's best bid/ask (join or improve),
because the flow model assumes we are the best price.

### 6.5 Inferring informed flow from the spread (live mode)

Competitive zero-profit dealers set the half-spread $s$ so that edge is zero:
$s = \mu(s+J)$. Hence $\mu = s/(s+J)$ and
$\lambda_I = 2\mu\lambda_U(s)e^{s/J}/(1-\mu)$. This is the Glosten–Milgrom zero-profit
condition [GM85] applied to the observed market spread.

---

## 7. Calibrating the model from trade history

**Code:** [`Scalper.py`](../Trading/Scalper.py) (`calibrate`, `mm_params`); also used by
[`PaperTrades/sim.py`](../PaperTrades/sim.py)

All quantities are in YES terms, over a window of recent trades.

| quantity | estimator | literature |
|---|---|---|
| $R_{\text{buy}}, R_{\text{sell}}$ | taker buys/sells per hour over a recent rate window (flow is bursty) | — |
| $m$ | mean trade size | — |
| permanent impact $I$ | $\operatorname{mean}[\text{side}\cdot(p_{t+1h}-p_t)]$ against the next **same-side** trade ≥ 1 h later (removes bounce) | permanent vs transitory impact [GH88, HS97, Has07] |
| $J$ | mean $\lvert\Delta p\rvert$ of those 1 h same-side moves, ≥ 1 tick | — |
| $\mu$ | $\operatorname{clip}(I/(s+J), \mu_{\text{floor}}, 0.9)$, from $E[v\mid\text{fill}] - p = \mu(s+J)$ | [GM85] |
| $A$ | $(1-\mu)R\,e^{k s}$ (noise flow if we quoted at fair value) | [AS08] |
| $\lambda_I$ | $\mu(R_{\text{buy}}+R_{\text{sell}})e^{s/J}$ | — |

**Identification caveat.** The intensity slope $k$ (how much more flow tighter quotes
attract) **cannot be identified from trades alone**, because we only see flow at the
market's current quotes. Extrapolating $e^{ks}$ over a 30c half-spread is not credible,
so the total gain is capped: $k_{\text{eff}} = \min(k, \ln(\text{flow\_cap})/s)$. The
default `flow_cap = 1` assumes no extra flow. This was set after a 3× cap predicted about
25× more fills than paper runs realised. A floor $\mu\ge 0.10$ is applied because quiet
markets still have informed traders [EKOP96].

---

## 8. Monte Carlo validation

**Code:** `py Trading/MarketMaker.py --simulate`

A synthetic market starts with public value $v=0.5$. Noise and informed traders arrive as
in Section 6.1. Informed moves become public after the trade. The model's quotes are
compared with a naive strategy (one tick either side, 100 shares, no skew) on the **same
random arrivals** (common random numbers, a standard variance-reduction technique
[Gla04]). The comparison reports mean PnL, sd, 5% tail, probability of loss and Sharpe
ratio.

---

## 9. Paper-trading simulator

**Code:** [`PaperTrades/sim.py`](../PaperTrades/sim.py), [`sources.py`](../PaperTrades/sources.py),
[`paper.py`](../PaperTrades/paper.py); simpler version in `py Trading/Scalper.py scalp`

### 9.1 Event-driven design

Everything is driven by two time-ordered events: `on_book` (a new book state) and
`on_trade` (a real print, converted to the quoted token's terms). Live websocket, REST
polling and replay of recorded data all go through the **same code**, so a live session
can be replayed exactly as a backtest.

### 9.2 Fill model

Virtual orders become live after a configurable latency. An order fills when:

- **trade-through:** a taker prints through our price. We would have been first, so
  fill = min(trade size, our size).
- **at-level:** a print at exactly our price. The queue ahead of us (the level size when
  we joined) trades first.
- **cross** (optional, off by default): resting orders on the other side at or through our
  price. This is usually unreliable, because such quotes blink in and out.

**Queue position** is modelled explicitly, as in stochastic order-book and queue models
[CST10, HLR15]. The queue ahead shrinks with trades at our level. With `prorata`
(default), it also shrinks with cancellations, spread evenly over the queue ahead and
behind. `conservative` ignores cancellations and `optimistic` assumes all were ahead of
us. Re-quoting at the same price keeps queue priority.

### 9.3 Anti-flicker filter

Bots that post and cancel quotes every few seconds drag a book-based fair value around.
`LevelAges` drops book levels younger than `min_level_age` seconds before the fair value
is computed.

---

## 10. Evaluation

**Code:** [`PaperTrades/analysis.py`](../PaperTrades/analysis.py), `py Trading/Scalper.py report`

| test | definition | what it checks | literature |
|---|---|---|---|
| PnL | cash + inventory marked to final fair value (and to mid) | profitability | — |
| **Markouts** | $\text{side}\times(\text{mid}_{t+h} - \text{fill price})\times\text{size}$ for $h\in\{1\text{m},5\text{m},30\text{m},2\text{h}\}$ | adverse selection: negative = picked off; the honest test of $\mu, J$ | [Has07, CJP15] |
| Fill-rate ratio | realised fills / model-expected fills while quoting | flow model ($k$, flow cap) | — |
| Forecast skill | target = VWAP of real trades in $(t, t+h]$; MAE, RMSE, bias; skill $=1-\text{MSE}/\text{MSE}_{\text{mid}}$ | does FairMV (and each component) beat the mid? | MSE skill score [Mur88] |
| Direction hit rate | when an estimate disagrees with the mid by >0.5c, how often the next trades land on its side | — | — |
| NNLS blend | non-negative least-squares weights over estimators that best predict the target (in-sample suggestion) | whether the blend weights should be retuned | [LH74] |
| Interval coverage | share of targets inside fv ± 1.28 sd | calibration of the reported uncertainty (should be about 80%) | [GBR07] |

---

## 11. Tipping-point windows for machine learning

**Code:** [`TipWindows.py`](../DataPipeline/TipWindows.py). Data: HuggingFace crypto 5m/15m trades.

Instead of sampling at fixed times, the series is sampled at **events**: sudden, lasting
re-pricings. This is the event-based sampling idea of [LdP18]. The windows have the shape
used by deep limit-order-book models [Ntk18, ZZR19, SC19]: `(n_tips, T=120, F=50)`, with
100 pre-event + 10 tip + 10 post points on a 10 s grid. The 50 features are price, the
arcsine value, buy/sell volume, trade count, book features, 10 bid/ask levels with sizes,
and time to expiry.

Tip definition, on $\tilde y$ = arcsine price after a rolling 3-point median (a robust
smoother that removes single-print outliers [Tuk77]):

1. **magnitude:** $|D(s)| = |\tilde y_{s+L-1} - \tilde y_{s-1}| \ge \theta$ (default 0.30);
2. **non-maximum suppression:** $|D(s)|$ is a local maximum, with peaks at least
   $L+\text{POST}$ apart;
3. **persistence:** the mean post-tip level keeps the sign and at least $\rho=0.6$ of
   the move;
4. **quiet lead-in:** the range over the preceding 10 minutes is at most $0.33|D(s)|$,
   which rejects continuations of earlier moves and noisy markets;
5. **coverage:** tip and post points lie inside observed data, and pre points are
   NaN-padded with a `valid` flag.

The dataset's stored order books hold the 10 levels *furthest* from the touch, so tips
are defined from trades only. The book columns are kept as deep-liquidity features.

---

## 12. Assumptions and limitations

| assumption | where | how to check |
|---|---|---|
| `trade_side_adjust` α = 0.5 (half of the spread is informational) | FairMV trades | markouts after taker prints; forecast skill by α |
| equicorrelation `fusion_corr` ρ = 0.2 | fusion | 80% interval coverage |
| σ² prior and its pseudo-count | volatility | realised variance on recorded books |
| `noise_sd` of user links | links | residuals of the link over time |
| exponential intensity $Ae^{-kd}$ and the flow cap | market maker | fill-rate ratio |
| exponential informed-move size, one-sided informed trading | market maker | markout distribution |
| fills only from prints and queue position (no hidden liquidity, no self-impact) | simulator | conservative vs optimistic queue modes bracket the result |
| volume-selected resolved sample | data | calibration curves split by volume bucket [PC13] |
| truncated trade history (≤1000 per market) | data | thin markets are complete; liquid ones reach back hours to days |

---

## 13. Method-to-code-to-literature map

| method | code | key references |
|---|---|---|
| prices as probabilities | everywhere | WZ04, WZ06, Man06, Arr08 |
| log-odds aggregation, delta method | `FairMV/core.py` | Sat14, Oeh92 |
| arcsine transform | `DataPipeline/TipWindows.py` | Bar47, Ans48 |
| Glosten–Milgrom mid, implied μ | `FairMV/book.py`, `Trading/MarketMaker.py` | GM85, CG83, EKOP96 |
| microprice (shrunk) | `FairMV/book.py` | Sto18, Gou13 |
| impact mid | `FairMV/book.py` | Kyl85 |
| bid–ask bounce correction | `FairMV/trades.py` | Rol84, GH88, HS97 |
| volatility with noise and sparse sampling | `FairMV/trades.py` | ZMA05, BR08, Gel13 |
| links, event sums | `FairMV/links.py` | Han03, PM |
| bias shifts | `FairMV/feeds.py` | SW10, Rot09, PC13 |
| inverse-variance, correlated fusion | `FairMV/combine.py` | BG69, Win81, CW99 |
| Student-t robust weighting | `FairMV/combine.py` | LLT89, DLR77 |
| Kalman local level | `FairMV/tracker.py`, `links.py` (move) | Kal60, Har89, DK12 |
| AS intensities, reservation price | `Trading/MarketMaker.py` | AS08, HS81, GLF13, CJP15 |
| Kelly / Merton sizing | `Trading/MarketMaker.py` | Kel56, Mer69, Tho06 |
| impact-based calibration | `Trading/Scalper.py` | GH88, HS97, Has07 |
| common random numbers | `Trading/MarketMaker.py` | Gla04 |
| queue-position fill simulation | `PaperTrades/sim.py` | CST10, HLR15, Gou13 |
| markouts | `PaperTrades/analysis.py` | Has07, CJP15 |
| skill score, NNLS, coverage | `PaperTrades/analysis.py` | Mur88, LH74, GBR07 |
| Brier, proper scoring | `DataPipeline/BuildML.py` | Bri50, GR07 |
| leakage, time-ordered splits, event sampling | `DataPipeline/BuildML.py`, `DataPipeline/TipWindows.py` | Kau12, LdP18 |
| LOB windows for deep learning | `DataPipeline/TipWindows.py` | ZZR19, Ntk18, SC19 |
| median smoothing | `DataPipeline/TipWindows.py` | Tuk77 |

---

## References

**Prediction markets**

- **[Arr08]** Arrow, K. J., Forsythe, R., Gorham, M., Hahn, R., Hanson, R., Ledyard, J. O., … Zitzewitz, E. (2008). The promise of prediction markets. *Science*, 320(5878), 877–878. doi:10.1126/science.1157679
- **[Han03]** Hanson, R. (2003). Combinatorial information market design. *Information Systems Frontiers*, 5(1), 107–119. doi:10.1023/A:1022058209073
- **[Man06]** Manski, C. F. (2006). Interpreting the predictions of prediction markets. *Economics Letters*, 91(3), 425–429. doi:10.1016/j.econlet.2006.01.004
- **[PC13]** Page, L., & Clemen, R. T. (2013). Do prediction markets produce well-calibrated probability forecasts? *The Economic Journal*, 123(568), 491–513. doi:10.1111/j.1468-0297.2012.02561.x
- **[Rot09]** Rothschild, D. (2009). Forecasting elections: Comparing prediction markets, polls, and their biases. *Public Opinion Quarterly*, 73(5), 895–916. doi:10.1093/poq/nfp082
- **[SW10]** Snowberg, E., & Wolfers, J. (2010). Explaining the favorite–long shot bias: Is it risk-love or misperceptions? *Journal of Political Economy*, 118(4), 723–746. doi:10.1086/655844
- **[WZ04]** Wolfers, J., & Zitzewitz, E. (2004). Prediction markets. *Journal of Economic Perspectives*, 18(2), 107–126. doi:10.1257/0895330041371321
- **[WZ06]** Wolfers, J., & Zitzewitz, E. (2006). Interpreting prediction market prices as probabilities. NBER Working Paper No. 12200. doi:10.3386/w12200

**Market microstructure and market making**

- **[AS08]** Avellaneda, M., & Stoikov, S. (2008). High-frequency trading in a limit order book. *Quantitative Finance*, 8(3), 217–224. doi:10.1080/14697680701381228
- **[CG83]** Copeland, T. E., & Galai, D. (1983). Information effects on the bid-ask spread. *The Journal of Finance*, 38(5), 1457–1469. doi:10.1111/j.1540-6261.1983.tb03834.x
- **[CJP15]** Cartea, Á., Jaimungal, S., & Penalva, J. (2015). *Algorithmic and High-Frequency Trading*. Cambridge University Press.
- **[CST10]** Cont, R., Stoikov, S., & Talreja, R. (2010). A stochastic model for order book dynamics. *Operations Research*, 58(3), 549–563. doi:10.1287/opre.1090.0780
- **[EKOP96]** Easley, D., Kiefer, N. M., O'Hara, M., & Paperman, J. B. (1996). Liquidity, information, and infrequently traded stocks. *The Journal of Finance*, 51(4), 1405–1436. doi:10.1111/j.1540-6261.1996.tb04074.x
- **[GH88]** Glosten, L. R., & Harris, L. E. (1988). Estimating the components of the bid/ask spread. *Journal of Financial Economics*, 21(1), 123–142. doi:10.1016/0304-405X(88)90034-7
- **[GLF13]** Guéant, O., Lehalle, C.-A., & Fernandez-Tapia, J. (2013). Dealing with the inventory risk: A solution to the market making problem. *Mathematics and Financial Economics*, 7(4), 477–507. doi:10.1007/s11579-012-0087-0
- **[GM85]** Glosten, L. R., & Milgrom, P. R. (1985). Bid, ask and transaction prices in a specialist market with heterogeneously informed traders. *Journal of Financial Economics*, 14(1), 71–100. doi:10.1016/0304-405X(85)90044-3
- **[Gou13]** Gould, M. D., Porter, M. A., Williams, S., McDonald, M., Fenn, D. J., & Howison, S. D. (2013). Limit order books. *Quantitative Finance*, 13(11), 1709–1742. doi:10.1080/14697688.2013.803148
- **[Has07]** Hasbrouck, J. (2007). *Empirical Market Microstructure*. Oxford University Press.
- **[HLR15]** Huang, W., Lehalle, C.-A., & Rosenbaum, M. (2015). Simulating and analyzing order book data: The queue-reactive model. *Journal of the American Statistical Association*, 110(509), 107–122. doi:10.1080/01621459.2014.982278
- **[HS81]** Ho, T., & Stoll, H. R. (1981). Optimal dealer pricing under transactions and return uncertainty. *Journal of Financial Economics*, 9(1), 47–73. doi:10.1016/0304-405X(81)90020-9
- **[HS97]** Huang, R. D., & Stoll, H. R. (1997). The components of the bid-ask spread: A general approach. *The Review of Financial Studies*, 10(4), 995–1034. doi:10.1093/rfs/10.4.995
- **[Kyl85]** Kyle, A. S. (1985). Continuous auctions and insider trading. *Econometrica*, 53(6), 1315–1335. doi:10.2307/1913210
- **[Rol84]** Roll, R. (1984). A simple implicit measure of the effective bid-ask spread in an efficient market. *The Journal of Finance*, 39(4), 1127–1139. doi:10.1111/j.1540-6261.1984.tb03897.x
- **[Sto18]** Stoikov, S. (2018). The micro-price: A high-frequency estimator of future prices. *Quantitative Finance*, 18(12), 1959–1966. doi:10.1080/14697688.2018.1489139

**Sizing**

- **[Kel56]** Kelly, J. L. (1956). A new interpretation of information rate. *Bell System Technical Journal*, 35(4), 917–926. doi:10.1002/j.1538-7305.1956.tb03809.x
- **[Mer69]** Merton, R. C. (1969). Lifetime portfolio selection under uncertainty: The continuous-time case. *The Review of Economics and Statistics*, 51(3), 247–257. doi:10.2307/1926560
- **[Tho06]** Thorp, E. O. (2006). The Kelly criterion in blackjack, sports betting and the stock market. In S. A. Zenios & W. T. Ziemba (Eds.), *Handbook of Asset and Liability Management*, Vol. 1 (pp. 385–428). North-Holland.

**Statistics, filtering and forecast combination**

- **[Ans48]** Anscombe, F. J. (1948). The transformation of Poisson, binomial and negative-binomial data. *Biometrika*, 35(3/4), 246–254. doi:10.2307/2332343
- **[Bar47]** Bartlett, M. S. (1947). The use of transformations. *Biometrics*, 3(1), 39–52. doi:10.2307/3001536
- **[BG69]** Bates, J. M., & Granger, C. W. J. (1969). The combination of forecasts. *Operational Research Quarterly*, 20(4), 451–468. doi:10.1057/jors.1969.103
- **[BR08]** Bandi, F. M., & Russell, J. R. (2008). Microstructure noise, realized variance, and optimal sampling. *The Review of Economic Studies*, 75(2), 339–369. doi:10.1111/j.1467-937X.2008.00474.x
- **[CW99]** Clemen, R. T., & Winkler, R. L. (1999). Combining probability distributions from experts in risk analysis. *Risk Analysis*, 19(2), 187–203. doi:10.1111/j.1539-6924.1999.tb00399.x
- **[DK12]** Durbin, J., & Koopman, S. J. (2012). *Time Series Analysis by State Space Methods* (2nd ed.). Oxford University Press.
- **[DLR77]** Dempster, A. P., Laird, N. M., & Rubin, D. B. (1977). Maximum likelihood from incomplete data via the EM algorithm. *Journal of the Royal Statistical Society: Series B*, 39(1), 1–38.
- **[Gel13]** Gelman, A., Carlin, J. B., Stern, H. S., Dunson, D. B., Vehtari, A., & Rubin, D. B. (2013). *Bayesian Data Analysis* (3rd ed.). CRC Press.
- **[Gla04]** Glasserman, P. (2004). *Monte Carlo Methods in Financial Engineering*. Springer.
- **[Har89]** Harvey, A. C. (1989). *Forecasting, Structural Time Series Models and the Kalman Filter*. Cambridge University Press.
- **[Kal60]** Kalman, R. E. (1960). A new approach to linear filtering and prediction problems. *Journal of Basic Engineering*, 82(1), 35–45. doi:10.1115/1.3662552
- **[LH74]** Lawson, C. L., & Hanson, R. J. (1974). *Solving Least Squares Problems*. Prentice-Hall.
- **[LLT89]** Lange, K. L., Little, R. J. A., & Taylor, J. M. G. (1989). Robust statistical modeling using the t distribution. *Journal of the American Statistical Association*, 84(408), 881–896. doi:10.1080/01621459.1989.10478852
- **[Oeh92]** Oehlert, G. W. (1992). A note on the delta method. *The American Statistician*, 46(1), 27–29. doi:10.1080/00031305.1992.10475842
- **[Sat14]** Satopää, V. A., Baron, J., Foster, D. P., Mellers, B. A., Tetlock, P. E., & Ungar, L. H. (2014). Combining multiple probability predictions using a simple logit model. *International Journal of Forecasting*, 30(2), 344–356. doi:10.1016/j.ijforecast.2013.09.009
- **[Tuk77]** Tukey, J. W. (1977). *Exploratory Data Analysis*. Addison-Wesley.
- **[Win81]** Winkler, R. L. (1981). Combining probability distributions from dependent information sources. *Management Science*, 27(4), 479–488. doi:10.1287/mnsc.27.4.479
- **[ZMA05]** Zhang, L., Mykland, P. A., & Aït-Sahalia, Y. (2005). A tale of two time scales: Determining integrated volatility with noisy high-frequency data. *Journal of the American Statistical Association*, 100(472), 1394–1411. doi:10.1198/016214505000000169

**Forecast evaluation**

- **[Bri50]** Brier, G. W. (1950). Verification of forecasts expressed in terms of probability. *Monthly Weather Review*, 78(1), 1–3.
- **[GBR07]** Gneiting, T., Balabdaoui, F., & Raftery, A. E. (2007). Probabilistic forecasts, calibration and sharpness. *Journal of the Royal Statistical Society: Series B*, 69(2), 243–268. doi:10.1111/j.1467-9868.2007.00587.x
- **[GR07]** Gneiting, T., & Raftery, A. E. (2007). Strictly proper scoring rules, prediction, and estimation. *Journal of the American Statistical Association*, 102(477), 359–378. doi:10.1198/016214506000001437
- **[Mur88]** Murphy, A. H. (1988). Skill scores based on the mean square error and their relationships to the correlation coefficient. *Monthly Weather Review*, 116(12), 2417–2424.

**Machine learning on financial data**

- **[Kau12]** Kaufman, S., Rosset, S., Perlich, C., & Stitelman, O. (2012). Leakage in data mining: Formulation, detection, and avoidance. *ACM Transactions on Knowledge Discovery from Data*, 6(4), 15:1–15:21. doi:10.1145/2382577.2382579
- **[LdP18]** López de Prado, M. (2018). *Advances in Financial Machine Learning*. Wiley.
- **[Ntk18]** Ntakaris, A., Magris, M., Kanniainen, J., Gabbouj, M., & Iosifidis, A. (2018). Benchmark dataset for mid-price forecasting of limit order book data with machine learning methods. *Journal of Forecasting*, 37(8), 852–866. doi:10.1002/for.2543
- **[SC19]** Sirignano, J., & Cont, R. (2019). Universal features of price formation in financial markets: Perspectives from deep learning. *Quantitative Finance*, 19(9), 1449–1459. doi:10.1080/14697688.2019.1622295
- **[ZZR19]** Zhang, Z., Zohren, S., & Roberts, S. (2019). DeepLOB: Deep convolutional neural networks for limit order books. *IEEE Transactions on Signal Processing*, 67(11), 3001–3012. doi:10.1109/TSP.2019.2907260

**Data and platform**

- **[HF26]** Misner, B. *polymarket-crypto-5m-15m* (dataset, MIT licence). Hugging Face. https://huggingface.co/datasets/BrockMisner/polymarket-crypto-5m-15m
- **[PM]** Polymarket. *Developer documentation: CLOB, Gamma and Data APIs; negative-risk markets*. https://docs.polymarket.com
