"""markouts.py - post-fill markout analysis across paper-trading runs.

Markout(h) per share = sign * (mid(t+h) - fill_price), sign=+1 buy / -1 sell,
mid(t+h) = last observed mid at or before t+h (book snapshots + quote events),
dropped if that observation is older than max(10 s, h/4) (offline gaps).
Settlement markout = sign * (payout - fill_price), payout in {0,1} for resolved markets;
"latest" uses the payout if resolved, else the market's current Gamma price.
"""
import glob, json, os, sys
import numpy as np, pandas as pd, requests

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = sorted(os.path.basename(d) for d in glob.glob(os.path.join(HERE, "runs", "live_*"))
              if os.path.exists(os.path.join(d, "fills.parquet")))   # every live run, incl. watchdog restarts
H = {"1s": 1, "10s": 10, "1m": 60, "5m": 300, "1h": 3600}


def mids(run):
    s = pd.read_parquet(os.path.join(HERE, "runs", run, "snapshots"), columns=["token_id", "fetch_ts", "mid"])
    s = s.rename(columns={"fetch_ts": "ts"})
    q = pd.read_parquet(os.path.join(HERE, "runs", run, "quotes.parquet"), columns=["ts", "token_id", "mkt_bid", "mkt_ask"])
    q["mid"] = (q.mkt_bid + q.mkt_ask) / 2
    m = pd.concat([s, q[["token_id", "ts", "mid"]]]).dropna()
    m["token_id"] = m.token_id.astype(str)
    return m.sort_values("ts")


def settlement(slugs):
    out = {}
    for sl in slugs:
        g = []
        for extra in ({}, {"closed": "true"}):   # closed markets only come back with closed=true
            try:
                g = requests.get("https://gamma-api.polymarket.com/markets", params={"slug": sl, **extra}, timeout=20).json()
            except Exception:
                g = []
            if g:
                break
        if not g:
            out[sl] = (None, None, None); continue
        g = g[0]
        toks = json.loads(g.get("clobTokenIds") or "[]")
        px = [float(x) for x in json.loads(g.get("outcomePrices") or "[]")]
        res = bool(g.get("closed")) and bool(px) and max(px) > 0.99
        out[sl] = (dict(zip(toks, px)) if res else None, g.get("endDate"), dict(zip(toks, px)))
    return out


def main(outdir):
    rows = []
    for run in RUNS:
        f = pd.read_parquet(os.path.join(HERE, "runs", run, "fills.parquet"))
        f["run"] = run
        f["token_id"] = f.token_id.astype(str)
        m = mids(run)
        for h, sec in H.items():
            tgt = f[["token_id", "ts"]].copy()
            tgt["t_h"] = tgt.ts + pd.Timedelta(seconds=sec)
            tgt["_i"] = np.arange(len(tgt))
            j = pd.merge_asof(tgt.sort_values("t_h"), m.rename(columns={"ts": "obs_ts"}),
                              left_on="t_h", right_on="obs_ts", by="token_id", direction="backward")
            stale = (j.t_h - j.obs_ts).dt.total_seconds() > max(10, sec / 4)
            j.loc[stale, "mid"] = np.nan
            f[f"mid_{h}"] = j.sort_values("_i")["mid"].to_numpy()
        rows.append(f)
    f = pd.concat(rows, ignore_index=True)
    f["sgn"] = f.side.map({"buy": 1, "sell": -1})
    st = settlement(f.slug.unique())
    f["payout"] = [(st[s][0] or {}).get(t, np.nan) for s, t in zip(f.slug, f.token_id)]
    f["latest"] = [(st[s][2] or {}).get(t, np.nan) for s, t in zip(f.slug, f.token_id)]   # resolved payout or today's price
    f["end_date"] = [st[s][1] for s in f.slug]
    for h in list(H) + ["settle", "latest"]:
        ref = f[h if h == "latest" else "payout"] if h in ("settle", "latest") else f[f"mid_{h}"]
        f[f"mo_{h}"] = f.sgn * (ref - f.price)          # $/share
        f[f"mo_{h}_usd"] = f[f"mo_{h}"] * f["size"]
    f["fv_edge"] = f.sgn * (f.fv - f.price)
    f["mid_at_fill"] = (f.mkt_bid + f.mkt_ask) / 2
    f["half_spread"] = f.sgn * (f.mid_at_fill - f.price)
    os.makedirs(outdir, exist_ok=True)
    f.to_parquet(os.path.join(outdir, "markouts.parquet"))
    print(len(f), "fills;", f.payout.notna().sum(), "with settlement")
    return f


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "runs", "analysis"))
