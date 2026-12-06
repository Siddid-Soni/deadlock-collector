"""Engagement Quality Score (EQS, 0–1, 0.5 = hero-typical) per (match_id, account_id). Win/loss is never used.

* Stage 2 EQS (replay telemetry): 35% trade efficiency (mean trade_eff_10s over ALL fights: fight_occurred, i.e.
  pro- or enemy-initiated, so ambushes count), 25% survival discipline (1 − share of engaged encounters that end in own death ≤ 10 s, with disadvantaged fights doubled),
  25% damage/min + kill participation, 15% objective damage/min + souls/min. Each part is z-scored within hero
  (population z when a hero has < 5 telemetry players), the weighted sum is re-standardised and mapped through Φ.
* Stage 1 EQS (all matches): Φ(z within hero of the mean z of souls/min, hero dmg/min, objective dmg/min, KP and
  −deaths/min) — i.e. PPS standardised within hero.
* game_state_10m / _15m: player net worth vs the match median (Stage 2 = boon net worth; Stage 1 proxy = value of
  owned shop items) → ahead (> +10%), behind (< −10%), else even.
"""
from __future__ import annotations

import math

import polars as pl

from . import config as C
from . import io
from . import taxonomy as T

OUT = C.ANALYSIS / "player_eqs.parquet"


def _phi(col: str) -> pl.Expr:
    return (0.5 * (1 + (pl.col(col) / math.sqrt(2)).map_batches(
        lambda s: pl.Series([math.erf(v) if v is not None else None for v in s.to_list()], dtype=pl.Float64))))


def _z_within_hero(df: pl.DataFrame, col: str, out: str, min_n: int = 5) -> pl.DataFrame:
    hz = (pl.col(col) - pl.col(col).mean().over("hero_id")) / pl.col(col).std().over("hero_id")
    gz = (pl.col(col) - pl.col(col).mean()) / pl.col(col).std()
    n = pl.col(col).count().over("hero_id")
    return df.with_columns(pl.when(n >= min_n).then(hz).otherwise(gz).fill_nan(0).fill_null(0).alias(out))


def _state(ratio: str) -> pl.Expr:
    return (pl.when(pl.col(ratio) > 1 + C.STATE_BAND).then(pl.lit("ahead"))
            .when(pl.col(ratio) < 1 - C.STATE_BAND).then(pl.lit("behind")).otherwise(pl.lit("even")))


def _stage1_networth_proxy() -> pl.DataFrame:
    cost = {k: v["cost"] for k, v in T.taxonomy().items()}
    for cv in io.asset_versions():
        for k, v in io.upgrade_items(cv).items():
            cost.setdefault(k, int(v.get("cost") or 0))
    b = io.stage1_upgrade_buys().with_columns(
        cost=pl.col("item_id").replace_strict(cost, default=0, return_dtype=pl.Int64))
    out = []
    for t in (600, 900):
        owned = b.filter((pl.col("t_buy") <= t) & (pl.col("t_gone").is_null() | (pl.col("t_gone") > t)))
        out.append(owned.group_by("match_id", "account_id").agg(pl.col("cost").sum().alias(f"nw_{t // 60}m_proxy")))
    p = io.stage1_players().select("match_id", "account_id")
    for o in out:
        p = p.join(o, on=["match_id", "account_id"], how="left")
    return p.fill_null(0)


def run(log=print) -> dict:
    p = io.stage1_players().select(
        "match_id", "account_id", "hero_id", "team", "client_version", "pool_tier", "player_badge", "lb_rank",
        "average_badge", "assigned_lane", "won", "pps", "souls_pm", "hero_dmg_pm", "obj_dmg_pm",
        "kill_participation", "deaths_pm", "z_souls_pm", "z_hero_dmg_pm", "z_obj_dmg_pm", "z_kill_participation",
        "z_deaths_pm", "enemy_hero_ids", "lane_opp_hero_ids", "ally_hero_ids")
    p = _z_within_hero(p, "pps", "pps_hz")
    p = p.with_columns(eqs_s1=_phi("pps_hz"))

    # Stage 2 components
    enc_path = C.ANALYSIS / "encounters.parquet"
    if enc_path.exists():
        allenc = pl.read_parquet(enc_path)
        enc = allenc.filter(pl.col("engaged"))
        e = enc.group_by("match_id", "account_id").agg(
            survival=1 - (pl.col("died_10s").cast(pl.Float64)
                          * pl.when(pl.col("numbers") == "1v2_disadv").then(2.0).otherwise(1.0)).sum()
            / pl.len().cast(pl.Float64),
            n_engaged=pl.len())
        # trade over ALL fights (pro- or enemy-initiated), so getting ambushed counts against the player
        fights = allenc.filter(pl.col("fight_occurred") if "fight_occurred" in allenc.columns else pl.col("engaged"))
        tr = fights.group_by("match_id", "account_id").agg(trade=pl.col("trade_eff_10s").mean(), n_fights=pl.len())
        e = e.join(tr, on=["match_id", "account_id"], how="full", coalesce=True).with_columns(
            pl.col("n_engaged").fill_null(0))
        s2 = p.join(e, on=["match_id", "account_id"], how="inner")
        if s2.height:
            s2 = s2.with_columns(damage_kp=(pl.col("z_hero_dmg_pm") + pl.col("z_kill_participation")) / 2,
                                 obj_souls=(pl.col("z_obj_dmg_pm") + pl.col("z_souls_pm")) / 2)
            s2 = _z_within_hero(s2, "trade", "z_trade")
            s2 = _z_within_hero(s2, "survival", "z_survival")
            w = C.EQS_W2
            s2 = s2.with_columns(comp=w["trade"] * pl.col("z_trade") + w["survival"] * pl.col("z_survival")
                                 + w["damage_kp"] * pl.col("damage_kp") + w["obj_souls"] * pl.col("obj_souls"))
            s2 = s2.with_columns(comp_z=((pl.col("comp") - pl.col("comp").mean()) / pl.col("comp").std())
                                 .fill_nan(0).fill_null(0))
            s2 = s2.with_columns(eqs_s2=_phi("comp_z")).select(
                "match_id", "account_id", "trade", "survival", "n_engaged", "n_fights", "eqs_s2")
            p = p.join(s2, on=["match_id", "account_id"], how="left")
    for c in ("trade", "survival", "eqs_s2"):
        if c not in p.columns:
            p = p.with_columns(pl.lit(None, pl.Float64).alias(c))
    for c in ("n_engaged", "n_fights"):
        if c not in p.columns:
            p = p.with_columns(pl.lit(None, pl.UInt32).alias(c))
    p = p.with_columns(eqs=pl.coalesce("eqs_s2", "eqs_s1"),
                       eqs_source=pl.when(pl.col("eqs_s2").is_not_null()).then(pl.lit("stage2"))
                       .otherwise(pl.lit("stage1")))

    # game state
    nw = _stage1_networth_proxy()
    st = io.stage2("state_1hz")
    if st.height:
        s2nw = (st.filter(pl.col("t_sec").is_in([600, 900])).select("match_id", "account_id", "t_sec", "net_worth")
                .pivot(on="t_sec", index=["match_id", "account_id"], values="net_worth"))
        s2nw = s2nw.rename({c: f"nw_{int(c) // 60}m_s2" for c in s2nw.columns if c.isdigit()})
        nw = nw.join(s2nw, on=["match_id", "account_id"], how="left")
    for t in (10, 15):
        src = pl.coalesce(f"nw_{t}m_s2", f"nw_{t}m_proxy") if f"nw_{t}m_s2" in nw.columns else pl.col(f"nw_{t}m_proxy")
        nw = nw.with_columns(src.cast(pl.Float64).alias(f"nw_{t}m"))
        nw = nw.with_columns((pl.col(f"nw_{t}m") / pl.col(f"nw_{t}m").median().over("match_id")).alias(f"nw_ratio_{t}m"))
        nw = nw.with_columns(_state(f"nw_ratio_{t}m").alias(f"game_state_{t}m"))
    p = p.join(nw.select("match_id", "account_id", "nw_10m", "nw_15m", "nw_ratio_10m", "nw_ratio_15m",
                         "game_state_10m", "game_state_15m"), on=["match_id", "account_id"], how="left")
    p = p.with_columns(good_engagement=pl.col("eqs") >= C.GOOD_EQS)
    io.write_parquet(p, OUT)
    rep = {"rows": p.height, "stage2_eqs": int(p["eqs_s2"].is_not_null().sum()),
           "good_engagement": round(float(p["good_engagement"].mean()), 3),
           "game_state_10m": dict(p["game_state_10m"].value_counts().iter_rows())}
    log(f"[eqs] {rep}")
    return rep
