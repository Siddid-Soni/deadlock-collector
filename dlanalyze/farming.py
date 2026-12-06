"""Zero-download farming baselines from state_1hz (+ combat_events for the out-of-combat mask).

Per player (Stage 2 replays):
* soul pace — net worth at every minute 1..25 and the marginal souls gained in that minute;
* dead time — seconds alive, out of combat (no hero damage dealt/taken within ±5 s) with no net-worth gain;
  longest streak overall and total idle minutes in 0–10 and 10–20 m;
* wave crowding — after 10:00, out-of-combat alive seconds spent on a lane (≤ lane_corridor_m of a lane polyline,
  data/map_assets) split by how many alive teammates stand within 30 m / 45 m (0, 1, 2+). Trooper souls are shared
  100% / 54% / 36% between 1 / 2 / 3 heroes, so 2+ teammates on a wave is a 3-way split.

Benchmarks (data/analysis/farming_benchmarks.parquet) aggregate the players with EQS ≥ GOOD_EQS in the Eternus pool
per (hero, Pos bucket core/utility/all): p25/p50/p75 of each metric. Per-player rows go to farming_players.parquet.
"""
from __future__ import annotations

import numpy as np
import polars as pl

from . import config as C
from . import gamedata as G
from . import io

OUT = C.ANALYSIS / "farming_benchmarks.parquet"
OUT_PLAYERS = C.ANALYSIS / "farming_players.parquet"
MINUTES = range(1, 26)
COMBAT_PAD_S = 5
CROWD_RANGES_M = (30, 45)
CROWD_FROM_S = 600
SHARE = {1: 1.0, 2: 0.54, 3: 0.36}


def _lane_points() -> np.ndarray:
    pts = [p for lp in G.map_spec()["lane_paths"] for p in lp["points"]]
    return np.asarray(pts, dtype=np.float64)


def player_farming(st: pl.DataFrame, cb: pl.DataFrame) -> pl.DataFrame:
    """One row per (match_id, account_id) of a single match's state_1hz / combat_events."""
    lane = _lane_points()
    corridor = C.m(G.map_spec().get("lane_corridor_m", 25))
    s = st.select("match_id", "account_id", "hero_id", "team", t=pl.col("t_sec").cast(pl.Int32),
                  x=pl.col("x").cast(pl.Float64), y=pl.col("y").cast(pl.Float64), z=pl.col("z").cast(pl.Float64),
                  alive="alive", nw=pl.col("net_worth").cast(pl.Int64)).sort("account_id", "t")
    # out-of-combat mask: any hero damage dealt or taken within ±COMBAT_PAD_S
    d = cb.filter(~pl.col("is_kill") & pl.col("attacker_id").is_not_null())
    tdmg = pl.concat([d.select(account_id=pl.col("attacker_id").cast(pl.UInt32), ts=pl.col("t_sec").floor().cast(pl.Int32)),
                      d.select(account_id=pl.col("victim_id").cast(pl.UInt32), ts=pl.col("t_sec").floor().cast(pl.Int32))]).unique()
    busy = (pl.concat([tdmg.with_columns(t=pl.col("ts") + k) for k in range(-COMBAT_PAD_S, COMBAT_PAD_S + 1)])
            .select("account_id", "t").unique().with_columns(busy=pl.lit(True)))
    s = s.with_columns(pl.col("account_id").cast(pl.UInt32)).join(busy, on=["account_id", "t"], how="left").with_columns(
        busy=pl.col("busy").fill_null(False))
    s = s.with_columns(gain=pl.col("nw").shift(-1).over("account_id") - pl.col("nw"))
    s = s.with_columns(idle=pl.col("alive") & ~pl.col("busy") & (pl.col("gain").fill_null(1) <= 0))
    s = s.with_columns(run=(pl.col("idle") != pl.col("idle").shift(1).over("account_id")).fill_null(True)
                       .cast(pl.Int32).cum_sum().over("account_id"))
    streak = (s.filter("idle").group_by("account_id", "run").agg(n=pl.len())
              .group_by("account_id").agg(idle_max_streak_s=pl.col("n").max()))
    idle = s.group_by("account_id").agg(
        idle_min_0_10=(pl.col("idle") & (pl.col("t") < 600)).sum() / 60,
        idle_min_10_20=(pl.col("idle") & pl.col("t").is_between(600, 1199)).sum() / 60,
        free_min_0_10=(pl.col("alive") & ~pl.col("busy") & (pl.col("t") < 600)).sum() / 60,
        free_min_10_20=(pl.col("alive") & ~pl.col("busy") & pl.col("t").is_between(600, 1199)).sum() / 60)
    # soul pace
    pace = s.filter(pl.col("t").is_in([60 * m for m in MINUTES]) | (pl.col("t") == 0)).select(
        "account_id", m=(pl.col("t") // 60), nw="nw").sort("account_id", "m")
    pace = pace.with_columns(spm=pl.col("nw") - pl.col("nw").shift(1).over("account_id")).filter(pl.col("m") >= 1)
    pw = pace.pivot(on="m", index="account_id", values=["nw", "spm"])
    pw = pw.rename({c: c.replace("nw_", "nw_m").replace("spm_", "spm_m") for c in pw.columns if c != "account_id"})
    # wave crowding (after 10:00, out of combat, alive, on a lane)
    c = s.filter((pl.col("t") >= CROWD_FROM_S) & pl.col("alive") & ~pl.col("busy"))
    if c.height:
        xy = c.select("x", "y").to_numpy()
        dmin = np.full(len(xy), np.inf)
        for i in range(0, len(lane), 64):
            blk = lane[i:i + 64]
            dmin = np.minimum(dmin, np.sqrt(((xy[:, None, :] - blk[None, :, :]) ** 2).sum(-1)).min(1))
        c = c.with_columns(on_lane=pl.Series(dmin <= corridor)).filter("on_lane")
    al = s.filter(pl.col("alive")).select("t", "team", "account_id", "x", "y", "z")
    cr = c.select("t", "team", "account_id", "x", "y", "z").join(al, on=["t", "team"], suffix="_o").filter(
        pl.col("account_id") != pl.col("account_id_o")).with_columns(
        dd=((pl.col("x") - pl.col("x_o")) ** 2 + (pl.col("y") - pl.col("y_o")) ** 2
            + (pl.col("z") - pl.col("z_o")) ** 2).sqrt())
    cnt = cr.group_by("account_id", "t").agg([(pl.col("dd") <= C.m(r)).sum().alias(f"n{r}") for r in CROWD_RANGES_M])
    cw = c.select("account_id", "t").join(cnt, on=["account_id", "t"], how="left").fill_null(0)
    crowd = cw.group_by("account_id").agg(
        lane_free_s=pl.len(),
        *[(pl.col(f"n{r}") == k).mean().alias(f"crowd{r}_{k}") for r in CROWD_RANGES_M for k in (0, 1)],
        *[(pl.col(f"n{r}") >= 2).mean().alias(f"crowd{r}_2p") for r in CROWD_RANGES_M],
        # expected trooper-soul share of the wave given the heroes sharing it (self + teammates in 30 m, cap 3)
        wave_share_30=pl.col("n30").clip(0, 2).add(1).replace_strict(SHARE, return_dtype=pl.Float64).mean())
    who = s.select("match_id", "account_id", "hero_id", "team").unique("account_id")
    return (who.join(idle, on="account_id", how="left").join(streak, on="account_id", how="left")
            .join(pw, on="account_id", how="left").join(crowd, on="account_id", how="left")
            .with_columns(pl.col("idle_max_streak_s").fill_null(0)))


def _bench(df: pl.DataFrame, metrics: list[str]) -> pl.DataFrame:
    rows = []
    for bucket in ("core", "utility", "all"):
        x = df if bucket == "all" else df.filter(pl.col("pos_bucket") == bucket)
        g = x.group_by("hero_id").agg(
            n=pl.len(), *[pl.col(m).quantile(q).alias(f"{m}__p{int(q * 100)}") for m in metrics for q in (.25, .5, .75)])
        rows.append(g.with_columns(pos_bucket=pl.lit(bucket)))
    return pl.concat(rows, how="diagonal_relaxed")


def run(log=print) -> dict:
    ids = sorted(io.stage2_match_ids())
    if not ids:
        return {}
    st_all, cb_all = io.stage2("state_1hz"), io.stage2("combat_events")
    parts = [player_farming(st_all.filter(pl.col("match_id") == m), cb_all.filter(pl.col("match_id") == m))
             for m in ids]
    fp = pl.concat(parts, how="diagonal_relaxed")
    eqs = pl.read_parquet(C.ANALYSIS / "player_eqs.parquet").select(
        "match_id", "account_id", "eqs", "pool_tier", "pos_bucket", "team_nw_rank_15m")
    fp = fp.join(eqs, on=["match_id", "account_id"], how="left")
    io.write_parquet(fp, OUT_PLAYERS)
    good = fp.filter((pl.col("eqs") >= C.GOOD_EQS) & pl.col("pool_tier").is_not_null())
    metrics = ([f"nw_m{m}" for m in MINUTES] + [f"spm_m{m}" for m in MINUTES]
               + ["idle_max_streak_s", "idle_min_0_10", "idle_min_10_20", "crowd30_0", "crowd30_1", "crowd30_2p",
                  "crowd45_0", "crowd45_1", "crowd45_2p", "wave_share_30"])
    metrics = [m for m in metrics if m in good.columns]
    b = _bench(good, metrics)
    io.write_parquet(b, OUT)
    rep = {"players": fp.height, "high_eqs_players": good.height, "bench_rows": b.height,
           "pop_median": {k: round(float(good[k].median()), 3) for k in
                          ("nw_m10", "nw_m20", "idle_max_streak_s", "idle_min_0_10", "idle_min_10_20", "crowd30_2p",
                           "crowd45_2p", "wave_share_30") if k in good.columns and good[k].drop_nulls().len()}}
    log(f"[farming] {rep}")
    return rep


def load() -> pl.DataFrame | None:
    return pl.read_parquet(OUT) if OUT.exists() else None


def hero_summary(hero_id: int, pos: str = "all") -> dict | None:
    """Compact benchmark block for query.py / self_diff."""
    b = load()
    if b is None:
        return None
    r = b.filter((pl.col("hero_id") == hero_id) & (pl.col("pos_bucket") == pos))
    if not r.height:
        return None
    r = r.row(0, named=True)
    g = lambda m, q=50: (round(r[f"{m}__p{q}"], 2) if r.get(f"{m}__p{q}") is not None else None)
    return {"hero_id": hero_id, "pos_bucket": pos, "n": r["n"],
            "nw": {m: [g(f"nw_m{m}", 25), g(f"nw_m{m}"), g(f"nw_m{m}", 75)] for m in (5, 10, 15, 20, 25)},
            "spm_10_20_median": [g(f"spm_m{m}") for m in range(11, 21)],
            "idle_max_streak_s": [g("idle_max_streak_s"), g("idle_max_streak_s", 75)],
            "idle_min_0_10": [g("idle_min_0_10"), g("idle_min_0_10", 75)],
            "idle_min_10_20": [g("idle_min_10_20"), g("idle_min_10_20", 75)],
            "crowd30": {"0": g("crowd30_0"), "1": g("crowd30_1"), "2+": g("crowd30_2p")},
            "crowd45": {"0": g("crowd45_0"), "1": g("crowd45_1"), "2+": g("crowd45_2p")},
            "wave_share_30": g("wave_share_30")}
