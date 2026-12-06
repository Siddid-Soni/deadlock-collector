"""Stage 2 telemetry → enemy_threat_profiles / player_playstyle / encounters (incremental per match_id).

Stage-1-only matches still get playstyle rows (phase "all": soul-spend ratio at 15 m from the Valve item history and
first-maxed ability from the ability-unlock history); telemetry columns are null for them (`has_telemetry=false`).
"""
from __future__ import annotations

import math

import numpy as np
import polars as pl

from . import config as C
from . import io
from . import damage as D
from . import gamedata as G
from . import taxonomy as T

OUT = {"threat": C.ANALYSIS / "enemy_threat_profiles.parquet",
       "playstyle": C.ANALYSIS / "_playstyle_raw.parquet",
       "encounters": C.ANALYSIS / "encounters.parquet",
       "raw_threat": C.ANALYSIS / "_threat_raw.parquet"}
TELEMETRY_VERSION = 4   # v2: combat-context mobility without ziplines; dmg_type 7 remapped
                        # v3: encounters gain enemy_engaged / fight_occurred / initiator (unbiased engage + trade)
                        # v4: encounters gain fight_zone + midpoint, team_nw_diff, Boon / ult-unlock fields and
                        #     enemy key-cooldown (ultimate / CC) casts in the prior 30 s
KEY_CD_WINDOW_S = 30.0     # enemy key ability cast within this many seconds before the window opened
KEY_CAST_GAP_S = 3.0       # a new cast = first damage event of that (attacker, ability) after ≥ 3 s silence
ENC_VISIBLE_MAX_M = 60     # an enemy shown on the minimap only opens an encounter inside sniper range
ENC_GAP_S = 3              # a pair's window re-opens after ≥ 3 s with the condition false
FIGHT_GAP_S = 6.0


def _phase_expr(col: str) -> pl.Expr:
    e = pl.lit(None, pl.String)
    for lo, hi, name in reversed(C.PHASES):
        e = pl.when((pl.col(col) >= lo) & (pl.col(col) < hi)).then(pl.lit(name)).otherwise(e)
    return e


# ── per-match threat raw rates ───────────────────────────────────────────────────────────────────────────────
def _burst(sp: pl.DataFrame) -> pl.DataFrame:
    if sp.is_empty():
        return pl.DataFrame(schema={"attacker_id": pl.UInt32, "burst_dmg": pl.Float64, "burst_n": pl.UInt32})
    sp = sp.with_columns(t_ms=(pl.col("t_sec") * 1000).cast(pl.Int64)).sort("attacker_id", "victim_id", "t_ms")
    win = sp.rolling(index_column="t_ms", period=f"{int(C.BURST_WINDOW_S * 1000)}i",
                     group_by=["attacker_id", "victim_id"]).agg(win=pl.col("dmg").sum())
    sp = sp.with_columns(win=win["win"])
    fl = sp.filter((pl.col("dmg") >= C.BURST_SINGLE) | (pl.col("win") >= C.BURST_WINDOW))
    if fl.is_empty():
        return pl.DataFrame(schema={"attacker_id": pl.UInt32, "burst_dmg": pl.Float64, "burst_n": pl.UInt32})
    fl = fl.with_columns(new=(pl.col("t_ms").diff().over("attacker_id", "victim_id").fill_null(10**9)
                              > C.BURST_WINDOW_S * 1000).cast(pl.Int32))
    fl = fl.with_columns(ep=pl.col("new").cum_sum().over("attacker_id", "victim_id"))
    ep = fl.group_by("attacker_id", "victim_id", "ep").agg(d=pl.max_horizontal("dmg", "win").max())
    return ep.group_by("attacker_id").agg(burst_dmg=pl.col("d").sum().cast(pl.Float64),
                                          burst_n=pl.len().cast(pl.UInt32))


def _dot(sp: pl.DataFrame) -> pl.DataFrame:
    small = sp.filter(pl.col("dmg") <= C.DOT_MAX_HIT).sort("attacker_id", "victim_id", "ability_id", "t_sec")
    if small.is_empty():
        return pl.DataFrame(schema={"attacker_id": pl.UInt32, "dot_dmg": pl.Float64})
    g = ["attacker_id", "victim_id", "ability_id"]
    small = small.with_columns(seg=(pl.col("t_sec").diff().over(g).fill_null(1e9) > C.DOT_MAX_GAP_S)
                               .cast(pl.Int32).cum_sum().over(g))
    seg = small.group_by(g + ["seg"]).agg(span=pl.col("t_sec").max() - pl.col("t_sec").min(), n=pl.len(),
                                          d=pl.col("dmg").sum())
    seg = seg.filter((pl.col("span") >= C.DOT_MIN_SPAN_S) & (pl.col("n") >= 3))
    return seg.group_by("attacker_id").agg(dot_dmg=pl.col("d").sum().cast(pl.Float64))


def _cc(st: pl.DataFrame, dmg: pl.DataFrame) -> pl.DataFrame:
    cc = st.filter((pl.col("active_mod_flags") & C.HARD_CC_MASK) != 0).select(
        "account_id", t=pl.col("t_sec").cast(pl.Int32))
    if cc.is_empty() or dmg.is_empty():
        return pl.DataFrame(schema={"attacker_id": pl.UInt32, "cc_s": pl.Float64})
    hits = dmg.select("attacker_id", "victim_id", ts=pl.col("t_sec").floor().cast(pl.Int32)).unique()
    hits = pl.concat([hits.with_columns(t=pl.col("ts") + k) for k in (0, 1, 2)]).select(
        "attacker_id", "victim_id", "t").unique()
    j = cc.join(hits, left_on=["account_id", "t"], right_on=["victim_id", "t"])
    j = j.with_columns(w=1.0 / pl.len().over("account_id", "t"))
    return j.group_by("attacker_id").agg(cc_s=pl.col("w").sum())


def _mobility_sustain(st: pl.DataFrame, dmg: pl.DataFrame) -> pl.DataFrame:
    """Mobility is measured only in combat context and never on zipline transit.

    * combat context = alive AND (an alive enemy within MOB_ENEMY_RANGE_M, or a hero-damage event involving the
      player within ±MOB_COMBAT_WINDOW_S)
    * zipline transit = runs of ≥ ZIPLINE_MIN_RUN consecutive seconds at ZIPLINE_SPEED_MS horizontal speed with
      within-run std ≤ ZIPLINE_RUN_STD m/s (measured: 22.0–22.75 m/s, std 0.4, median z 1227 u vs 384 u overall),
      widened by ±1 s for mount/dismount
    * airborne = z > 4 m above the ±2 s floor; speed burst = > 15 m/s in one second (below teleport distance)
    """
    g = "account_id"
    s = st.sort(g, "t_sec").with_columns(
        x=pl.col("x").cast(pl.Float64), y=pl.col("y").cast(pl.Float64), z=pl.col("z").cast(pl.Float64),
        t=pl.col("t_sec").cast(pl.Int32))
    s = s.with_columns(
        prev_alive=pl.col("alive").shift(1).over(g).fill_null(False),
        dt=pl.col("t").diff().over(g),
        dxy=((pl.col("x").diff() ** 2 + pl.col("y").diff() ** 2).sqrt()).over(g),
        dhp=pl.col("hp_pct").cast(pl.Int16).diff().over(g),
        floor=pl.col("z").rolling_min(window_size=5, center=True, min_samples=1).over(g),
    )
    ok = pl.col("alive") & pl.col("prev_alive") & (pl.col("dt") == 1)
    lo, hi = C.ZIPLINE_SPEED_MS
    s = s.with_columns(v=pl.col("dxy") / C.U_PER_M).with_columns(
        zl=(ok & pl.col("v").is_between(lo, hi)).fill_null(False))
    s = s.with_columns(run=(pl.col("zl") != pl.col("zl").shift(1)).cum_sum().over(g))
    s = s.with_columns(rn=pl.len().over(g, "run"), rstd=pl.col("v").std().over(g, "run"))
    s = s.with_columns(zip0=pl.col("zl") & (pl.col("rn") >= C.ZIPLINE_MIN_RUN)
                       & (pl.col("rstd").fill_null(99) <= C.ZIPLINE_RUN_STD))
    s = s.with_columns(zip=(pl.col("zip0") | pl.col("zip0").shift(1).over(g).fill_null(False)
                            | pl.col("zip0").shift(-1).over(g).fill_null(False)))
    # combat context: nearest alive enemy within range, or own damage dealt/taken within ±window
    al = s.filter(pl.col("alive")).select("t", g, "team", "x", "y", "z")
    pair = al.join(al, on="t", suffix="_e").filter(pl.col("team") != pl.col("team_e"))
    near = (pair.with_columns(d=((pl.col("x") - pl.col("x_e")) ** 2 + (pl.col("y") - pl.col("y_e")) ** 2
                                 + (pl.col("z") - pl.col("z_e")) ** 2).sqrt())
            .group_by(g, "t").agg(near=(pl.col("d") <= C.m(C.MOB_ENEMY_RANGE_M)).any()))
    tdmg = (pl.concat([dmg.select(account_id="attacker_id", ts=pl.col("t_sec").floor().cast(pl.Int32)),
                       dmg.select(account_id="victim_id", ts=pl.col("t_sec").floor().cast(pl.Int32))]).unique())
    w = C.MOB_COMBAT_WINDOW_S
    dwin = pl.concat([tdmg.with_columns(t=pl.col("ts") + k) for k in range(-w, w + 1)]).select(g, "t").unique() \
        .with_columns(dw=pl.lit(True))
    incombat = pl.concat([tdmg.with_columns(t=pl.col("ts") + k) for k in range(C.COMBAT_MEMORY_S + 1)]).select(
        g, "t").unique().with_columns(ic=pl.lit(True))
    s = (s.join(near, on=[g, "t"], how="left").join(dwin, on=[g, "t"], how="left")
         .join(incombat, on=[g, "t"], how="left"))
    ctx = pl.col("alive") & (pl.col("near").fill_null(False) | pl.col("dw").fill_null(False)) & ~pl.col("zip")
    return s.group_by(g).agg(
        alive_s=pl.col("alive").sum(),
        ctx_s=ctx.sum(),
        zip_s=(pl.col("alive") & pl.col("zip")).sum(),
        air_s=(ctx & ((pl.col("z") - pl.col("floor")) > C.AIRBORNE_U)).sum(),
        speed_bursts=(ctx & ok & (pl.col("dxy") > C.SPEED_BURST_U) & (pl.col("dxy") < C.TELEPORT_U)).sum(),
        heal_pct=pl.when(ok & pl.col("ic").fill_null(False) & (pl.col("dhp") > 0)).then(pl.col("dhp"))
        .otherwise(0).sum().cast(pl.Float64),
    )


def threat_raw(mid: int, st: pl.DataFrame, cb: pl.DataFrame, duration_s: float, log=print) -> pl.DataFrame:
    cb, rep = D.classify(cb)
    D.warn(rep, log, {(mid, a): h for a, h in zip(st["account_id"].to_list(), st["hero_id"].to_list())})
    dmg = cb.filter(~pl.col("is_kill") & pl.col("attacker_id").is_not_null() & (pl.col("dmg") > 0))
    mins = max(duration_s / 60.0, 1.0)
    players = st.select("account_id", "hero_id", "team").unique("account_id")
    by = dmg.group_by("attacker_id").agg(
        gun=pl.col("dmg").filter(pl.col("dmg_type") == C.DMG_GUN).sum().cast(pl.Float64),
        melee=pl.col("dmg").filter(pl.col("dmg_type") == C.DMG_MELEE).sum().cast(pl.Float64),
        spirit=pl.col("dmg").filter(pl.col("dmg_type") == C.DMG_SPIRIT).sum().cast(pl.Float64),
        remapped=pl.col("dmg").filter(pl.col("dmg_type_raw") != pl.col("dmg_type")).sum().cast(pl.Float64),
        unresolved=pl.col("dmg").filter(pl.col("dmg_type") == -1).sum().cast(pl.Float64))
    sp = dmg.filter(pl.col("dmg_type") == C.DMG_SPIRIT)
    ms = _mobility_sustain(st, dmg)
    df = (players.join(by, left_on="account_id", right_on="attacker_id", how="left")
          .join(_burst(sp), left_on="account_id", right_on="attacker_id", how="left")
          .join(_dot(sp), left_on="account_id", right_on="attacker_id", how="left")
          .join(_cc(st, dmg), left_on="account_id", right_on="attacker_id", how="left")
          .join(ms, on="account_id", how="left").fill_null(0))
    alive_m = (pl.col("alive_s").cast(pl.Float64) / 60).clip(lower_bound=1.0)
    ctx_m = (pl.col("ctx_s").cast(pl.Float64) / 60).clip(lower_bound=1.0)
    return df.select(
        pl.lit(mid, pl.UInt64).alias("match_id"), "account_id", "hero_id", "team",
        raw_gun_sustained=pl.col("gun") / mins, raw_melee_pressure=pl.col("melee") / mins,
        raw_spirit_burst=pl.col("burst_dmg") / mins, raw_spirit_tick_dot=pl.col("dot_dmg") / mins,
        raw_hard_cc_lockdown=pl.col("cc_s") / mins,
        air_frac=pl.col("air_s") / pl.col("ctx_s").clip(lower_bound=1),
        bursts_pm=pl.col("speed_bursts") / ctx_m,
        raw_sustain_heal=pl.col("heal_pct") / alive_m,
        spirit_pm=pl.col("spirit") / mins, burst_episodes=pl.col("burst_n"),
        combat_ctx_share=pl.col("ctx_s") / pl.col("alive_s").clip(lower_bound=1),
        zipline_share=pl.col("zip_s") / pl.col("alive_s").clip(lower_bound=1),
        remapped_dmg_pm=pl.col("remapped") / mins, unresolved_dmg_pm=pl.col("unresolved") / mins,
    ).with_columns(raw_mobility_airborne=0.5 * pl.col("air_frac") / 0.25 + 0.5 * pl.col("bursts_pm") / 6.0,
                   telemetry_version=pl.lit(TELEMETRY_VERSION, pl.UInt8))


def normalise(raw: pl.DataFrame) -> tuple[pl.DataFrame, dict]:
    caps = {}
    for ax in C.THREAT_AXES:
        col = raw[f"raw_{ax}"]
        p90 = float(col.quantile(0.9)) if raw.height >= 60 else None
        caps[ax] = max(p90, 1e-6) if p90 else C.THREAT_CAPS[ax]
    out = raw.with_columns([(pl.col(f"raw_{ax}") / caps[ax]).clip(0, 1).round(4).alias(ax) for ax in C.THREAT_AXES])
    return out, caps


# ── per-match playstyle + encounters ─────────────────────────────────────────────────────────────────────────
def _inventory_intervals(ie: pl.DataFrame) -> pl.DataFrame:
    """(account_id, item_id, t_in, t_out) from item_events; t_out = next removal of that item, else +inf."""
    acq = ie.filter(pl.col("action").is_in(["buy", "upgrade"])).select("account_id", "item_id", t_in="t_sec")
    rem = ie.filter(pl.col("action").is_in(["sell", "consumed", "sell_derived", "consumed_derived"])).select(
        "account_id", "item_id", t_out="t_sec").sort("t_out")
    acq = acq.sort("t_in")
    j = acq.join_asof(rem, left_on="t_in", right_on="t_out", by=["account_id", "item_id"], strategy="forward",
                      check_sortedness=False)
    return j.with_columns(t_out=pl.col("t_out").fill_null(1e9))


def key_casts(cb: pl.DataFrame, st: pl.DataFrame) -> pl.DataFrame:
    """(account_id, ability_id, t_cast) of every key-ability cast (ultimate / verified CC, gamedata.key_abilities):
    the first damage event of that (attacker, ability) after ≥ KEY_CAST_GAP_S of silence, any victim. Abilities
    that never deal damage are invisible here."""
    keys = G.key_abilities()
    hero = dict(zip(st["account_id"].to_list(), st["hero_id"].to_list()))
    pairs = [(a, ab) for a, h in hero.items() for ab in keys.get(h, {})]
    if not pairs or not cb.height:
        return pl.DataFrame(schema={"account_id": pl.UInt32, "ability_id": pl.UInt32, "t_cast": pl.Float64})
    want = pl.DataFrame(pairs, schema={"account_id": pl.UInt32, "ability_id": pl.UInt32}, orient="row")
    d = (cb.filter(~pl.col("is_kill") & pl.col("ability_id").is_not_null())
         .select(account_id=pl.col("attacker_id").cast(pl.UInt32), ability_id=pl.col("ability_id").cast(pl.UInt32),
                 t_cast=pl.col("t_sec").cast(pl.Float64))
         .join(want, on=["account_id", "ability_id"], how="semi").sort("t_cast"))
    d = d.with_columns(new=pl.col("t_cast").diff().over("account_id", "ability_id").fill_null(1e9) >= KEY_CAST_GAP_S)
    return d.filter("new").drop("new")


def _enemy_key_casts(enc: pl.DataFrame, cb: pl.DataFrame, st: pl.DataFrame) -> pl.DataFrame:
    """Per window: B's key casts in (t − 30 s, t): most recent ability + seconds since, and every distinct key
    ability B spent in that span (enemy_key_ids_30s / enemy_key_secs_30s, aligned)."""
    casts = key_casts(cb, st)
    k3 = ["t", "account_id", "account_id_b"]
    empty = pl.DataFrame(schema={"t": pl.Int32, "account_id": pl.UInt32, "account_id_b": pl.UInt32,
                                 "enemy_last_key_ability_id": pl.UInt32, "secs_since_enemy_key_cd": pl.Float32,
                                 "enemy_key_ids_30s": pl.List(pl.UInt32), "enemy_key_secs_30s": pl.List(pl.Float32)})
    if not casts.height:
        return empty
    j = (enc.select(*k3).with_columns(pl.col("account_id_b").cast(pl.UInt32))
         .join(casts.rename({"account_id": "account_id_b"}), on="account_id_b")
         .filter((pl.col("t_cast") < pl.col("t")) & (pl.col("t_cast") >= pl.col("t") - KEY_CD_WINDOW_S))
         .with_columns(secs=(pl.col("t") - pl.col("t_cast")).cast(pl.Float32)))
    if not j.height:
        return empty
    per = j.group_by(*k3, "ability_id").agg(secs=pl.col("secs").min()).sort("secs")
    out = per.group_by(k3, maintain_order=True).agg(
        enemy_last_key_ability_id=pl.col("ability_id").first(), secs_since_enemy_key_cd=pl.col("secs").first(),
        enemy_key_ids_30s=pl.col("ability_id"), enemy_key_secs_30s=pl.col("secs"))
    return out.with_columns(pl.col("t").cast(pl.Int32), pl.col("account_id").cast(pl.UInt32),
                            pl.col("account_id_b").cast(pl.UInt32))


def playstyle_and_encounters(mid: int, st: pl.DataFrame, cb: pl.DataFrame, ie: pl.DataFrame
                             ) -> tuple[pl.DataFrame, pl.DataFrame]:
    dmg = cb.filter(~pl.col("is_kill") & pl.col("attacker_id").is_not_null() & (pl.col("dmg") > 0))
    kills = cb.filter(pl.col("is_kill"))
    pos = st.select("account_id", "hero_id", "team", t=pl.col("t_sec").cast(pl.Int32), x=pl.col("x").cast(pl.Float64),
                    y=pl.col("y").cast(pl.Float64), z=pl.col("z").cast(pl.Float64), yaw=pl.col("yaw").cast(pl.Float64),
                    hp="hp_pct", alive="alive", vis="enemy_visible", nw="net_worth")
    alive = pos.filter(pl.col("alive"))
    dist = lambda a, b: ((pl.col(f"x{a}") - pl.col(f"x{b}")) ** 2 + (pl.col(f"y{a}") - pl.col(f"y{b}")) ** 2
                         + (pl.col(f"z{a}") - pl.col(f"z{b}")) ** 2).sqrt()

    # isolation: nearest alive teammate > 40 m
    a2 = alive.select("t", "team", "account_id", "x", "y", "z")
    tm = a2.join(a2, on=["t", "team"], suffix="_o").filter(pl.col("account_id") != pl.col("account_id_o"))
    near = tm.with_columns(d=dist("", "_o")).group_by("account_id", "t").agg(dmin=pl.col("d").min())
    iso = alive.select("account_id", "t").join(near, on=["account_id", "t"], how="left").with_columns(
        isolated=pl.col("dmin").is_null() | (pl.col("dmin") > C.m(C.ISOLATION_M)), phase=_phase_expr("t"))

    # engage range + flank angle on every damage instance
    d = dmg.with_columns(t=pl.col("t_sec").floor().cast(pl.Int32))
    pa = alive.select("account_id", "t", xa="x", ya="y", za="z")
    pv = alive.select("account_id", "t", xv="x", yv="y", zv="z", yawv="yaw")
    d = (d.join(pa, left_on=["attacker_id", "t"], right_on=["account_id", "t"])
         .join(pv, left_on=["victim_id", "t"], right_on=["account_id", "t"]))
    ang = (pl.arctan2(pl.col("ya") - pl.col("yv"), pl.col("xa") - pl.col("xv")).degrees() - pl.col("yawv"))
    d = d.with_columns(rng_m=dist("a", "v") / C.U_PER_M,
                       flank=((ang % 360 + 360) % 360).map_elements(lambda a: 360 - a if a > 180 else a,
                                                                     return_dtype=pl.Float64),
                       phase=_phase_expr("t"))

    # fights → entry delay
    ev = dmg.select("t_sec", "attacker_id", "victim_id").sort("t_sec")
    ev = ev.with_columns(fight=(pl.col("t_sec").diff().fill_null(1e9) > FIGHT_GAP_S).cast(pl.Int32).cum_sum())
    fsum = ev.group_by("fight").agg(t0=pl.col("t_sec").min(), n=pl.concat_list("attacker_id", "victim_id").list.explode()
                                    .n_unique())
    first = ev.group_by("fight", "attacker_id").agg(t1=pl.col("t_sec").min())
    entry = first.join(fsum.filter(pl.col("n") >= 3), on="fight").with_columns(
        delay=pl.col("t1") - pl.col("t0"), phase=_phase_expr("t0")).rename({"attacker_id": "account_id"})

    # damage / deaths per phase
    dk = dmg.with_columns(phase=_phase_expr("t_sec")).group_by("attacker_id", "phase").agg(
        dmg=pl.col("dmg").sum()).rename({"attacker_id": "account_id"})
    dd = kills.with_columns(phase=_phase_expr("t_sec")).group_by("victim_id", "phase").agg(
        deaths=pl.len()).rename({"victim_id": "account_id"})

    def per_phase(df, aggs, key="account_id"):
        a = df.group_by(key, "phase").agg(aggs)
        b = df.group_by(key).agg(aggs).with_columns(phase=pl.lit("all"))
        return pl.concat([a, b.select(a.columns)])

    ps = per_phase(iso, [pl.col("isolated").mean().alias("isolation_rate"), pl.len().alias("alive_s")])
    ps = ps.join(per_phase(d.rename({"attacker_id": "account_id"}),
                           [pl.col("rng_m").median().alias("engage_range_m"),
                            pl.col("flank").median().alias("flank_angle_deg")]), on=["account_id", "phase"], how="left")
    ps = ps.join(per_phase(entry, [pl.col("delay").mean().alias("entry_delay_s"), pl.len().alias("fights")]),
                 on=["account_id", "phase"], how="left")
    ps = ps.join(per_phase(dk, [pl.col("dmg").sum().alias("hero_dmg")]), on=["account_id", "phase"], how="left")
    ps = ps.join(per_phase(dd, [pl.col("deaths").sum().alias("deaths")]), on=["account_id", "phase"], how="left")
    ps = ps.with_columns(pl.lit(mid, pl.UInt64).alias("match_id"), pl.col("hero_dmg").fill_null(0),
                         pl.col("deaths").fill_null(0), pl.col("fights").fill_null(0))

    # encounters (A = perspective player, B = enemy)
    ok = alive.filter(pl.col("hp") >= C.ENC_MIN_HP)
    A = ok.select("t", "account_id", "hero_id", "team", "x", "y", "z", "nw", "hp")
    B = ok.select("t", "account_id", "hero_id", "team", "x", "y", "z", "nw", "hp", "vis")
    pr = A.join(B, on="t", suffix="_b").filter(pl.col("team") != pl.col("team_b")).with_columns(dist=dist("", "_b"))
    pr = pr.filter((pl.col("dist") <= C.m(C.ENC_RANGE_M))
                   | (pl.col("vis") & (pl.col("dist") <= C.m(ENC_VISIBLE_MAX_M)))).sort("account_id", "account_id_b", "t")
    pr = pr.with_columns(start=(pl.col("t").diff().over("account_id", "account_id_b").fill_null(999) > ENC_GAP_S))
    enc = pr.filter(pl.col("start")).select(
        "t", "account_id", "hero_id", "team", "account_id_b", "hero_id_b", "dist", "hp", "hp_b",
        soul_diff=pl.col("nw").cast(pl.Int64) - pl.col("nw_b").cast(pl.Int64),
        nw_a=pl.col("nw").cast(pl.Int32), nw_b=pl.col("nw_b").cast(pl.Int32),
        mx=((pl.col("x") + pl.col("x_b")) / 2).round(0), my=((pl.col("y") + pl.col("y_b")) / 2).round(0),
        mz=((pl.col("z") + pl.col("z_b")) / 2).round(0))
    if enc.is_empty():
        return ps, pl.DataFrame()
    # zone of the window's midpoint from A's side; team net-worth lead (A's team − B's team, all 6 incl. dead)
    tnw = pos.group_by("t", "team").agg(tnw=pl.col("nw").cast(pl.Int64).sum())
    enc = (enc.join(tnw, on=["t", "team"], how="left")
           .join(tnw.rename({"team": "team_x", "tnw": "tnw_e"}), on="t", how="left")
           .filter(pl.col("team_x") != pl.col("team")).drop("team_x")
           .with_columns(team_nw_diff=(pl.col("tnw") - pl.col("tnw_e")).cast(pl.Int32)).drop("tnw", "tnw_e"))
    enc = enc.with_columns(fight_zone=G.zone_expr("mx", "my", "mz", "team", "t"),
                           pro_boon=G.boon_expr("nw_a"), enemy_boon=G.boon_expr("nw_b"))
    enc = enc.with_columns(boon_diff=pl.col("pro_boon") - pl.col("enemy_boon"),
                           pro_ult_unlocked=pl.col("nw_a") >= G.ULT_SOULS,
                           enemy_ult_unlocked=pl.col("nw_b") >= G.ULT_SOULS)
    enc = enc.join(_enemy_key_casts(enc, cb, st), on=["t", "account_id", "account_id_b"], how="left").with_columns(
        enemy_key_cd_used_30s=pl.col("enemy_last_key_ability_id").is_not_null())
    # numbers within 30 m of A
    cnt = (enc.select("t", "account_id", "account_id_b", "team").join(
        alive.select("t", "team", xo="x", yo="y", zo="z"), on="t", suffix="_o")
        .join(alive.select("t", "account_id", xa="x", ya="y", za="z"), on=["t", "account_id"])
        .with_columns(dd=dist("a", "o"))
        .filter(pl.col("dd") <= C.m(C.NUMBERS_RANGE_M))
        .group_by("t", "account_id", "account_id_b").agg(
            n_ally=(pl.col("team_o") == pl.col("team")).sum(), n_enemy=(pl.col("team_o") != pl.col("team")).sum()))
    enc = enc.join(cnt, on=["t", "account_id", "account_id_b"], how="left").with_columns(
        n_ally=pl.col("n_ally").fill_null(1).clip(lower_bound=1), n_enemy=pl.col("n_enemy").fill_null(0))
    enc = enc.with_columns(numbers=pl.when((pl.col("n_ally") == 1) & (pl.col("n_enemy") <= 1)).then(pl.lit("1v1"))
                           .when(pl.col("n_ally") > pl.col("n_enemy")).then(pl.lit("2v1_adv"))
                           .when(pl.col("n_ally") < pl.col("n_enemy")).then(pl.lit("1v2_disadv"))
                           .otherwise(pl.lit("teamfight")))
    # outcomes in [t0, t0+5] / [t0, t0+10]
    dd_ = dmg.select("attacker_id", "victim_id", "t_sec", "dmg")
    base = enc.select("t", "account_id", "account_id_b")
    out_ = (base.join(dd_, left_on="account_id", right_on="attacker_id")
            .filter((pl.col("t_sec") >= pl.col("t")) & (pl.col("t_sec") < pl.col("t") + C.TRADE_S))
            .group_by("t", "account_id", "account_id_b").agg(
                d_out=pl.col("dmg").sum(),
                engaged=((pl.col("victim_id") == pl.col("account_id_b")) & (pl.col("t_sec") < pl.col("t") + C.ENGAGE_S)).any(),
                t_first=pl.col("t_sec").filter(pl.col("victim_id") == pl.col("account_id_b")).min()))
    in_ = (base.join(dd_, left_on="account_id", right_on="victim_id")
           .filter((pl.col("t_sec") >= pl.col("t")) & (pl.col("t_sec") < pl.col("t") + C.TRADE_S))
           .group_by("t", "account_id", "account_id_b").agg(
               d_in=pl.col("dmg").sum(),
               enemy_engaged=((pl.col("attacker_id") == pl.col("account_id_b"))
                              & (pl.col("t_sec") < pl.col("t") + C.ENGAGE_S)).any(),
               t_first_in=pl.col("t_sec").filter(pl.col("attacker_id") == pl.col("account_id_b")).min()))
    kk = kills.select("attacker_id", "victim_id", "t_sec")
    died = (base.join(kk, left_on="account_id", right_on="victim_id")
            .filter((pl.col("t_sec") >= pl.col("t")) & (pl.col("t_sec") < pl.col("t") + C.TRADE_S))
            .group_by("t", "account_id", "account_id_b").agg(died_10s=pl.lit(True)))
    killed = (base.join(kk, left_on="account_id", right_on="attacker_id")
              .filter((pl.col("t_sec") >= pl.col("t")) & (pl.col("t_sec") < pl.col("t") + C.TRADE_S))
              .group_by("t", "account_id", "account_id_b").agg(kill_10s=pl.lit(True)))
    k3 = ["t", "account_id", "account_id_b"]
    enc = (enc.join(out_, on=k3, how="left").join(in_, on=k3, how="left").join(died, on=k3, how="left")
           .join(killed, on=k3, how="left")
           .with_columns(pl.col("d_out").fill_null(0), pl.col("d_in").fill_null(0),
                         pl.col("engaged").fill_null(False), pl.col("enemy_engaged").fill_null(False),
                         pl.col("died_10s").fill_null(False),
                         pl.col("kill_10s").fill_null(False)))
    enc = enc.with_columns(
        trade_eff_10s=pl.when(pl.col("d_out") + pl.col("d_in") > 0)
        .then(pl.col("d_out") / (pl.col("d_out") + pl.col("d_in"))),
        engage_delay_s=pl.col("t_first") - pl.col("t"),
        # engaged = A hit B ≤ 5 s (A's willingness to engage); enemy_engaged = B hit A ≤ 5 s; a fight happened if
        # either did. initiator = who landed the first A↔B hit in the window ("a" | "b" | null).
        fight_occurred=pl.col("engaged") | pl.col("enemy_engaged"),
        initiator=pl.when(pl.col("t_first").is_not_null() & (pl.col("t_first_in").is_null()
                                                             | (pl.col("t_first") <= pl.col("t_first_in"))))
        .then(pl.lit("a")).when(pl.col("t_first_in").is_not_null()).then(pl.lit("b")))
    # item snapshots
    iv = _inventory_intervals(ie)
    snap = lambda who, name: (enc.select("t", "account_id", "account_id_b", key=pl.col(who))
                              .join(iv, left_on="key", right_on="account_id")
                              .filter((pl.col("t_in") <= pl.col("t")) & (pl.col("t_out") > pl.col("t")))
                              .group_by(k3).agg(pl.col("item_id").unique().sort().alias(name)))
    enc = enc.join(snap("account_id", "items_a"), on=k3, how="left").join(snap("account_id_b", "items_b"), on=k3,
                                                                           how="left")
    enc = enc.with_columns(pl.lit(mid, pl.UInt64).alias("match_id"), phase=_phase_expr("t"),
                           dist_m=(pl.col("dist") / C.U_PER_M).round(1)).drop("dist", "t_first", "t_first_in")
    return ps, enc.rename({"t": "t_sec", "account_id_b": "enemy_account_id", "hero_id_b": "enemy_hero_id",
                           "hp": "hp_a", "hp_b": "hp_b"})


# ── Stage-1 playstyle (all players) ──────────────────────────────────────────────────────────────────────────
def stage1_playstyle() -> pl.DataFrame:
    tax = T.taxonomy()
    slot = {k: v["slot_type"] for k, v in tax.items()}
    cost = {k: v["cost"] for k, v in tax.items()}
    for cv in io.asset_versions():           # items not in the latest shop: fall back to that patch's items.json
        for k, v in io.upgrade_items(cv).items():
            slot.setdefault(k, v.get("item_slot_type"))
            cost.setdefault(k, int(v.get("cost") or 0))
    b = io.stage1_upgrade_buys().filter(pl.col("t_buy") <= 900).with_columns(
        slot=pl.col("item_id").replace_strict(slot, default=None, return_dtype=pl.String),
        cost=pl.col("item_id").replace_strict(cost, default=0, return_dtype=pl.Int64))
    # owned at 15:00 (bought ≤ 900 s, not sold/consumed before 900 s)
    b = b.filter(pl.col("t_gone").is_null() | (pl.col("t_gone") > 900))
    sp = b.group_by("match_id", "account_id").agg(
        [pl.col("cost").filter(pl.col("slot") == s).sum().alias(f"spend15_{s}") for s in ("weapon", "vitality", "spirit")])
    tot = pl.sum_horizontal("spend15_weapon", "spend15_vitality", "spend15_spirit")
    sp = sp.with_columns([(pl.col(f"spend15_{s}") / tot).round(3).alias(f"spend15_{s}_ratio")
                          for s in ("weapon", "vitality", "spirit")])
    ab = io.stage1_ability_points().filter(pl.col("level") == 3).sort("t_sec").group_by(
        "match_id", "account_id").agg(first_maxed_ability=pl.col("ability_id").first(),
                                      first_maxed_t=pl.col("t_sec").first())
    p = io.stage1_players().select("match_id", "account_id", "hero_id", "team", "client_version", "pool_tier")
    return p.join(sp, on=["match_id", "account_id"], how="left").join(ab, on=["match_id", "account_id"], how="left")


# ── driver ───────────────────────────────────────────────────────────────────────────────────────────────────
def _existing(name: str) -> pl.DataFrame | None:
    return pl.read_parquet(OUT[name]) if OUT[name].exists() else None


def run(rebuild: bool = False, log=print) -> dict:
    C.ensure_dirs()
    matches = io.stage2("matches")
    ids = set(matches["match_id"].to_list()) if matches.height else set()
    prev = {k: (None if rebuild else _existing(k)) for k in ("raw_threat", "playstyle", "encounters")}
    if prev["raw_threat"] is not None and (
            "telemetry_version" not in prev["raw_threat"].columns
            or prev["raw_threat"]["telemetry_version"].min() != TELEMETRY_VERSION):
        log(f"[telemetry] cache is from an older telemetry version → rebuilding all matches")
        prev = {k: None for k in prev}
    done = set(prev["raw_threat"]["match_id"].to_list()) if prev["raw_threat"] is not None else set()
    todo = sorted(ids - done)
    log(f"[telemetry] {len(ids)} Stage 2 matches committed, {len(done & ids)} cached, {len(todo)} new")
    st_all, cb_all, ie_all = io.stage2("state_1hz"), io.stage2("combat_events"), io.stage2("item_events")
    raws, pss, encs = [], [], []
    for mid in todo:
        st = st_all.filter(pl.col("match_id") == mid)
        cb = cb_all.filter(pl.col("match_id") == mid)
        ie = ie_all.filter(pl.col("match_id") == mid) if ie_all.height else ie_all
        dur = float(matches.filter(pl.col("match_id") == mid)["duration_s"][0])
        raws.append(threat_raw(mid, st, cb, dur, log))
        ps, enc = playstyle_and_encounters(mid, st, cb, ie)
        pss.append(ps)
        if enc.height:
            encs.append(enc)
    cat = lambda old, new: pl.concat(([old] if old is not None else []) + new, how="diagonal_relaxed") \
        if (old is not None or new) else None
    raw = cat(prev["raw_threat"], raws)
    ps2 = cat(prev["playstyle"], pss)
    enc = cat(prev["encounters"], encs)
    for name, df in (("raw_threat", raw), ("playstyle", ps2), ("encounters", enc)):
        if df is not None:
            io.write_parquet(df.filter(pl.col("match_id").is_in(list(ids))), OUT[name])
    rep = {"stage2_matches": len(ids), "new": len(todo)}
    if raw is not None:
        thr, caps = normalise(raw)
        io.write_parquet(thr, OUT["threat"])
        rep |= {"threat_rows": thr.height, "caps": {k: round(v, 2) for k, v in caps.items()}}
    # merged playstyle table: Stage 1 base for every player + telemetry phases where available
    s1 = stage1_playstyle()
    rows = [s1.with_columns(phase=pl.lit("all"))]
    if ps2 is not None:
        tele = ps2.with_columns(hero_dmg_pm=pl.col("hero_dmg") / (pl.col("alive_s").cast(pl.Float64) / 60).clip(lower_bound=1))
        allrow = s1.join(tele.filter(pl.col("phase") == "all").drop("phase"), on=["match_id", "account_id"], how="left")
        ph = s1.select("match_id", "account_id", "hero_id", "team", "client_version", "pool_tier").join(
            tele.filter(pl.col("phase") != "all"), on=["match_id", "account_id"], how="inner")
        rows = [allrow.with_columns(phase=pl.lit("all")), ph]
    play = pl.concat(rows, how="diagonal_relaxed").with_columns(
        has_telemetry=pl.col("match_id").is_in(list(ids)))
    io.write_parquet(play, C.ANALYSIS / "player_playstyle.parquet")
    rep |= {"playstyle_rows": play.height, "encounters": enc.height if enc is not None else 0}
    return rep


def empirical_hero_threats() -> dict[int, dict]:
    if not OUT["threat"].exists():
        return {}
    thr = pl.read_parquet(OUT["threat"])
    agg = thr.group_by("hero_id").agg([pl.col(ax).mean() for ax in C.THREAT_AXES] + [pl.len().alias("n")])
    return {int(r["hero_id"]): {"n": int(r["n"]), "vec": {ax: float(r[ax]) for ax in C.THREAT_AXES}}
            for r in agg.iter_rows(named=True)}
