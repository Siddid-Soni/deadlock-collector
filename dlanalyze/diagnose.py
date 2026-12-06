"""Loss & low-performance root-cause diagnostics (zero downloads; data/analysis + data/stage1/2 only).

EQS in this project is Φ(z) ∈ (0, 1) with 0.5 = typical for the hero; the thresholds below are on the z scale:
high = z ≥ +0.5 (EQS ≥ 0.691), low = z ≤ −0.5 (EQS ≤ 0.309).

Part A — `failure_modes(engine, query, allrows)` → query.py Section 6 "Pitfalls (Why Pros Tank Here)":
  the top-K most similar low-EQS games of the hero vs the top-K similar high-EQS games (and high-EQS losses):
  missed counter gaps, trap buys, 4.8k spike delay and, on replayed games, outnumbered / bad-zone deaths, early
  economy (10 m net worth, 3.2k ult unlock) and premature fight entry (entry delay, engages into an unspent enemy
  key ability).

Part B — `diagnose_match(match_id, hero)` / `diagnose_frames(frames, hero)` (analyze.py diagnose, self_diff.py):
  a deterministic, mutually exclusive outcome class (good_game_team_diff > lead_throw > personal_collapse >
  outscaled_or_wrong_tempo; wins → won / won_low_eqs) plus ranked root causes across six pillars against the
  hero's similar high-EQS peers, each with numbers and timestamps. `--explain-export` writes a ~500-token
  Post-Mortem Evidence Packet job for a harness subagent; `--explain-ingest` validates that every cause it cites
  is a packet fact id.

Precomputed by `build()` (analyze.py all): deaths.parquet (every replay death with killer, zone, numbers, nearest
ally, richness vs the enemy team, respawn, 90 s team swing, incoming damage bucket and CC in the last 10 s) and
diag_players.parquet (3.2k unlock time, early deaths, 5/10 m net worth).
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from statistics import NormalDist

import numpy as np
import polars as pl

from . import config as C
from . import damage as DM
from . import gamedata as G
from . import io
from . import items_state as IS

ND = NormalDist()
Z_HIGH, Z_LOW = 0.5, -0.5
EQS_HIGH, EQS_LOW = ND.cdf(Z_HIGH), ND.cdf(Z_LOW)
FAIL_K_MIN, FAIL_K_MAX = 15, 20
FAIL_MIN_N = 5                   # low-EQS sample floor for any Section 6 bullet
GAP_PICK_MIN, GAP_PICK_DROP, GAP_LATE_MIN = 0.25, 0.15, 4.0
TRAP_PICK_GAP, TRAP_MIN_N = 0.12, 4
BAD_ZONES = ("enemy_walker", "midboss")          # + rift_bridge while the victim's team leads (enemy comeback bubble)
LEAD_PCT, LEAD_FROM_S, SWING_S = 0.08, 900, 120
MIDBOSS_LEAD_PCT = 0.15
TEAM_BAD_N, TEAM_BAD_MEAN = 2, -0.35
LATE_COUNTER_MIN = 4.0
COUNTER_LIFT_MIN = 1.3
EARLY_S = 600
OUT_DEATHS = C.ANALYSIS / "deaths.parquet"
OUT_PLAYERS = C.ANALYSIS / "diag_players.parquet"
OUT_PM = C.ANALYSIS / "postmortems.parquet"
JOB_DIR = C.JOBS / "postmortem"
BUCKET = {C.DMG_GUN: "gun_sustained", C.DMG_MELEE: "melee_pressure"}


def eqs_z(e: float | None) -> float | None:
    if e is None or (isinstance(e, float) and np.isnan(e)):
        return None
    return float(ND.inv_cdf(min(max(float(e), 1e-4), 1 - 1e-4)))


def _mmss(t) -> str:
    t = int(round(float(t)))
    return f"{t // 60}:{t % 60:02d}"


def _robust(you, vals, higher_bad: bool) -> float:
    """Deviation of `you` from the peer median in robust SDs (IQR/1.349), signed so positive = worse."""
    v = np.asarray([x for x in vals if x is not None and not np.isnan(x)], dtype=float)
    if you is None or len(v) < 3:
        return 0.0
    med = float(np.median(v))
    sd = max(float(np.subtract(*np.percentile(v, [75, 25]))) / 1.349, 1e-9, 0.05 * abs(med))
    d = (you - med) / sd
    return float(d if higher_bad else -d)


# ── per-match building blocks (work on one or many matches of Stage 2 frames) ───────────────────────────────
def team_curve(st: pl.DataFrame) -> pl.DataFrame:
    """(match_id, t) → nw0, nw1: team net-worth sums per second."""
    s = st.group_by("match_id", "t_sec", "team").agg(nw=pl.col("net_worth").cast(pl.Int64).sum())
    a = s.filter(pl.col("team") == 0).select("match_id", t=pl.col("t_sec").cast(pl.Int32), nw0="nw")
    b = s.filter(pl.col("team") == 1).select("match_id", t=pl.col("t_sec").cast(pl.Int32), nw1="nw")
    return a.join(b, on=["match_id", "t"]).sort("match_id", "t")


def _hits(cb: pl.DataFrame) -> pl.DataFrame:
    """Hero→hero damage with a threat bucket per hit (gun / melee; spirit hits ≤ DOT_MAX_HIT → tick DoT, else burst)."""
    cb, _ = DM.classify(cb)
    d = cb.filter(~pl.col("is_kill") & pl.col("attacker_id").is_not_null() & (pl.col("dmg") > 0))
    return d.with_columns(
        bucket=pl.when(pl.col("dmg_type") == C.DMG_GUN).then(pl.lit("gun_sustained"))
        .when(pl.col("dmg_type") == C.DMG_MELEE).then(pl.lit("melee_pressure"))
        .when(pl.col("dmg") <= C.DOT_MAX_HIT).then(pl.lit("spirit_tick_dot")).otherwise(pl.lit("spirit_burst")),
        attacker_id=pl.col("attacker_id").cast(pl.UInt32), victim_id=pl.col("victim_id").cast(pl.UInt32))


def death_table(st: pl.DataFrame, cb: pl.DataFrame, enc: pl.DataFrame | None) -> pl.DataFrame:
    k = cb.filter(pl.col("is_kill") & pl.col("victim_id").is_not_null()).select(
        "match_id", account_id=pl.col("victim_id").cast(pl.UInt32), killer_id=pl.col("attacker_id").cast(pl.UInt32),
        t_sec=pl.col("t_sec").cast(pl.Float64)).sort("match_id", "t_sec")
    if not k.height:
        return pl.DataFrame()
    k = k.with_columns(first_blood=pl.col("t_sec").rank("ordinal").over("match_id") == 1,
                       ts=(pl.col("t_sec").floor() - 1).clip(lower_bound=0).cast(pl.Int32))
    pos = st.select("match_id", account_id=pl.col("account_id").cast(pl.UInt32), ts=pl.col("t_sec").cast(pl.Int32),
                    team=pl.col("team").cast(pl.Int8), hero_id=pl.col("hero_id").cast(pl.UInt8),
                    x=pl.col("x").cast(pl.Float64), y=pl.col("y").cast(pl.Float64), z=pl.col("z").cast(pl.Float64),
                    alive="alive", nw=pl.col("net_worth").cast(pl.Int64))
    d = k.join(pos, on=["match_id", "account_id", "ts"])
    kp = pos.select("match_id", killer_id="account_id", ts="ts", killer_hero_id="hero_id", killer_nw="nw")
    d = d.join(kp, on=["match_id", "killer_id", "ts"], how="left")
    d = d.with_columns(zone=G.zone_expr("x", "y", "z", "team", "ts"))
    # nearest alive teammate
    al = pos.filter("alive").select("match_id", "ts", "team", account_id_o="account_id", xo="x", yo="y", zo="z")
    nn = (d.select("match_id", "account_id", "ts", "team", "x", "y", "z").join(al, on=["match_id", "ts", "team"])
          .filter(pl.col("account_id") != pl.col("account_id_o"))
          .with_columns(dd=((pl.col("x") - pl.col("xo")) ** 2 + (pl.col("y") - pl.col("yo")) ** 2
                            + (pl.col("z") - pl.col("zo")) ** 2).sqrt() / C.U_PER_M)
          .group_by("match_id", "account_id", "ts").agg(ally_dist_m=pl.col("dd").min()))
    d = d.join(nn, on=["match_id", "account_id", "ts"], how="left")
    # richness vs the enemy team, team lead, 90 s swing
    tm = pos.group_by("match_id", "ts", "team").agg(team_nw=pl.col("nw").sum(), team_avg=pl.col("nw").mean())
    en = tm.select("match_id", "ts", team=(1 - pl.col("team")).cast(pl.Int8), enemy_nw="team_nw", enemy_avg="team_avg")
    d = d.join(tm.select("match_id", "ts", "team", "team_nw"), on=["match_id", "ts", "team"], how="left").join(
        en, on=["match_id", "ts", "team"], how="left")
    later = tm.join(en, on=["match_id", "ts", "team"]).select(
        "match_id", "team", ts=pl.col("ts") - 90, diff_90=pl.col("team_nw") - pl.col("enemy_nw"))
    d = d.join(later, on=["match_id", "ts", "team"], how="left").with_columns(
        team_nw_diff=pl.col("team_nw") - pl.col("enemy_nw"),
        team_lead_pct=(pl.col("team_nw") - pl.col("enemy_nw")) / pl.col("enemy_nw").clip(lower_bound=1),
        rich_pct=pl.col("nw") / pl.col("enemy_avg").clip(lower_bound=1) - 1)
    d = d.with_columns(swing_90=pl.col("diff_90") - pl.col("team_nw_diff"))
    # respawn: seconds to the next alive second
    alive = pos.filter("alive").select("match_id", "account_id", t_alive=pl.col("ts").cast(pl.Float64)).sort("t_alive")
    d = d.with_columns(t_look=pl.col("t_sec") + 1.5).sort("t_look").join_asof(
        alive, left_on="t_look", right_on="t_alive", by=["match_id", "account_id"], strategy="forward",
        check_sortedness=False).with_columns(respawn_s=pl.col("t_alive") - pl.col("t_sec")).drop("t_look")
    # encounter numbers: the victim's latest window in the prior 60 s
    if enc is not None and enc.height:
        e = enc.select("match_id", account_id=pl.col("account_id").cast(pl.UInt32),
                       t_win=pl.col("t_sec").cast(pl.Float64), numbers="numbers").sort("t_win")
        d = d.sort("t_sec").join_asof(e, left_on="t_sec", right_on="t_win", by=["match_id", "account_id"],
                                      strategy="backward", tolerance=60.0,
                                      check_sortedness=False)
    else:
        d = d.with_columns(numbers=pl.lit(None, pl.String))
    # incoming damage / CC in the last 10 s
    h = _hits(cb)
    hs = h.select("match_id", account_id="victim_id", sec=pl.col("t_sec").floor().cast(pl.Int32), dmg="dmg",
                  bucket="bucket", attacker_id="attacker_id")
    win = d.select("match_id", "account_id", "t_sec", d0=pl.col("t_sec").floor().cast(pl.Int32))
    win = pl.concat([win.with_columns(sec=pl.col("d0") - j) for j in range(0, 11)])
    inc = win.join(hs, on=["match_id", "account_id", "sec"])
    hero_of = pos.select("match_id", attacker_id="account_id", att_hero="hero_id").unique()
    inc = inc.join(hero_of, on=["match_id", "attacker_id"], how="left")
    tot = inc.group_by("match_id", "account_id", "t_sec").agg(incoming_10s=pl.col("dmg").sum())
    tb = (inc.group_by("match_id", "account_id", "t_sec", "bucket").agg(b=pl.col("dmg").sum())
          .sort("b", descending=True).group_by("match_id", "account_id", "t_sec")
          .agg(top_bucket=pl.col("bucket").first(), top_bucket_dmg=pl.col("b").first()))
    ta = (inc.group_by("match_id", "account_id", "t_sec", "att_hero").agg(a=pl.col("dmg").sum())
          .sort("a", descending=True).group_by("match_id", "account_id", "t_sec")
          .agg(top_attacker_hero_id=pl.col("att_hero").first()))
    ccs = st.filter((pl.col("active_mod_flags") & C.HARD_CC_MASK) != 0).select(
        "match_id", account_id=pl.col("account_id").cast(pl.UInt32), sec=pl.col("t_sec").cast(pl.Int32))
    cc = win.join(ccs, on=["match_id", "account_id", "sec"]).group_by("match_id", "account_id", "t_sec").agg(
        cc_10s=pl.len())
    for x in (tot, tb, ta, cc):
        d = d.join(x, on=["match_id", "account_id", "t_sec"], how="left")
    d = d.with_columns(
        cc_10s=pl.col("cc_10s").fill_null(0), incoming_10s=pl.col("incoming_10s").fill_null(0),
        top_bucket=pl.when(pl.col("cc_10s").fill_null(0) >= 3).then(pl.lit("hard_cc_lockdown"))
        .otherwise(pl.col("top_bucket")),
        pre_ult_vs_ult=(pl.col("nw") < G.ULT_SOULS) & (pl.col("killer_nw") >= G.ULT_SOULS),
        bad_zone=pl.col("zone").is_in(list(BAD_ZONES))
        | ((pl.col("zone") == "rift_bridge") & (pl.col("team_nw_diff") > 0)))
    return d.select("match_id", "account_id", "hero_id", "team", "t_sec", "killer_id", "killer_hero_id",
                    "first_blood", "zone", "bad_zone", "numbers", "ally_dist_m", "nw", "killer_nw", "enemy_avg",
                    "rich_pct", "team_nw_diff", "team_lead_pct", "swing_90", "respawn_s", "incoming_10s",
                    "top_bucket", "top_attacker_hero_id", "cc_10s", "pre_ult_vs_ult").sort("match_id", "t_sec")


def player_macro(st: pl.DataFrame, deaths: pl.DataFrame) -> pl.DataFrame:
    s = st.select("match_id", account_id=pl.col("account_id").cast(pl.UInt32), t=pl.col("t_sec").cast(pl.Int32),
                  nw=pl.col("net_worth").cast(pl.Int64))
    ult = s.filter(pl.col("nw") >= G.ULT_SOULS).group_by("match_id", "account_id").agg(t_ult_s=pl.col("t").min())
    at = lambda m: s.filter(pl.col("t") == 60 * m).select("match_id", "account_id", pl.col("nw").alias(f"nw_{m}m"))  # noqa: E731
    base = s.select("match_id", "account_id").unique()
    out = base.join(ult, on=["match_id", "account_id"], how="left").join(at(5), on=["match_id", "account_id"], how="left") \
        .join(at(10), on=["match_id", "account_id"], how="left")
    if deaths.height:
        dd = deaths.group_by("match_id", "account_id").agg(
            deaths=pl.len(), early_deaths=(pl.col("t_sec") < EARLY_S).sum(),
            outnumbered_deaths=(pl.col("numbers") == "1v2_disadv").sum(), bad_zone_deaths=pl.col("bad_zone").sum())
        out = out.join(dd, on=["match_id", "account_id"], how="left")
    return out.with_columns([pl.col(c).fill_null(0) for c in ("deaths", "early_deaths", "outnumbered_deaths",
                                                              "bad_zone_deaths") if c in out.columns])


def build(log=print) -> dict:
    ids = sorted(io.stage2_match_ids())
    if not ids:
        return {}
    st_all, cb_all = io.stage2("state_1hz"), io.stage2("combat_events")
    enc = pl.read_parquet(C.ANALYSIS / "encounters.parquet") if (C.ANALYSIS / "encounters.parquet").exists() else None
    ds, ps = [], []
    for m in ids:
        st, cb = st_all.filter(pl.col("match_id") == m), cb_all.filter(pl.col("match_id") == m)
        e = enc.filter(pl.col("match_id") == m) if enc is not None else None
        d = death_table(st, cb, e)
        if d.height:
            ds.append(d)
        ps.append(player_macro(st, d if d.height else pl.DataFrame()))
    deaths = pl.concat(ds, how="diagonal_relaxed")
    io.write_parquet(deaths, OUT_DEATHS)
    io.write_parquet(pl.concat(ps, how="diagonal_relaxed"), OUT_PLAYERS)
    rep = {"matches": len(ids), "deaths": deaths.height,
           "outnumbered_share": round(float((deaths["numbers"] == "1v2_disadv").mean()), 3),
           "bad_zone_share": round(float(deaths["bad_zone"].mean()), 3),
           "zone_share": {k: round(n / deaths.height, 3) for k, n in deaths["zone"].value_counts().iter_rows()},
           "rich_death_share": round(float((deaths["rich_pct"] > 0).mean()), 3),
           "median_respawn_s": float(deaths["respawn_s"].median())}
    log(f"[diagnose] {rep}")
    return rep


def _load(p: Path) -> pl.DataFrame | None:
    return pl.read_parquet(p) if p.exists() else None


# ── Part A: Section 6 ─────────────────────────────────────────────────────────────────────────────────────────
def _band(rows: pl.DataFrame, cond: pl.Expr, k: int) -> pl.DataFrame:
    b = rows.filter(cond)
    t1 = b.filter(pl.col("pool_tier") == "tier1_strict")
    return (t1 if t1.height >= k else b).sort("sim", descending=True).head(k)


def _teammate_z(eqs: pl.DataFrame, rows: pl.DataFrame) -> pl.DataFrame:
    """Per row: teammates' EQS z (mean, count ≤ −0.5)."""
    m = rows.select("match_id", "account_id", "team").join(
        eqs.select("match_id", "team", acc_o="account_id", e="eqs"), on=["match_id", "team"]).filter(
        pl.col("acc_o") != pl.col("account_id")).with_columns(
        z=pl.col("e").clip(1e-4, 1 - 1e-4).map_elements(ND.inv_cdf, return_dtype=pl.Float64))
    return m.group_by("match_id", "account_id").agg(mate_z_mean=pl.col("z").mean(), mates_low=(pl.col("z") <= Z_LOW).sum())


def failure_modes(eng, q, allrows: pl.DataFrame) -> dict:
    k = min(max(q.k, FAIL_K_MIN), FAIL_K_MAX)
    hi = _band(allrows, pl.col("eqs") >= EQS_HIGH, k)
    lo = _band(allrows, pl.col("eqs") <= EQS_LOW, k)
    hl = _band(allrows, (pl.col("eqs") >= EQS_HIGH) & ~pl.col("won").fill_null(True), k)
    out = {"k": k, "thresholds": {"high_eqs": round(EQS_HIGH, 3), "low_eqs": round(EQS_LOW, 3), "z": [Z_LOW, Z_HIGH]},
           "n_high": hi.height, "n_low": lo.height, "n_high_losses": hl.height,
           "low_loss_rate": round(float((~lo["won"].fill_null(True)).mean()), 3) if lo.height else None,
           "high_loss_rate": round(float((~hi["won"].fill_null(True)).mean()), 3) if hi.height else None,
           "counter_gaps": [], "trap_buys": [], "spike": None, "stage2": None, "high_eqs_losses": None, "bullets": []}
    sig = []                                     # (magnitude, text, kind)
    if lo.height >= FAIL_MIN_N and hi.height >= FAIL_MIN_N:
        ph = eng._pick_table(hi, None).select("item_id", hp="pick", hn="n", ht="t")
        pw = eng._pick_table(lo, None).select("item_id", lp="pick", ln="n", lt="t")
        pt = ph.join(pw, on="item_id", how="full", coalesce=True).with_columns(
            [pl.col(c).fill_null(0) for c in ("hp", "lp", "hn", "ln")])
        for r in pt.iter_rows(named=True):
            tx = eng.tax.get(r["item_id"])
            if not tx:
                continue
            hmed = float(np.median(r["ht"])) / 60 if r["ht"] else None
            lmed = float(np.median(r["lt"])) / 60 if r["lt"] else None
            if tx["is_reactive_counter"] and r["hp"] >= GAP_PICK_MIN:
                drop = r["hp"] - r["lp"]
                late = (lmed - hmed) if (lmed is not None and hmed is not None and r["ln"] >= 3) else None
                if drop >= GAP_PICK_DROP or (late is not None and late >= GAP_LATE_MIN):
                    g = {"item": tx["name"], "counters": tx["counter_buckets"], "high_pick": round(r["hp"], 2),
                         "low_pick": round(r["lp"], 2), "high_med_min": round(hmed, 1) if hmed else None,
                         "low_med_min": round(lmed, 1) if lmed else None, "late_min": round(late, 1) if late else None}
                    out["counter_gaps"].append(g)
                    mag = max(drop / GAP_PICK_DROP, (late or 0) / GAP_LATE_MIN)
                    why = (f"{r['hp']:.0%} vs {r['lp']:.0%} pick" if drop >= GAP_PICK_DROP else "")
                    if late is not None and late >= GAP_LATE_MIN:
                        why += ("; " if why else "") + f"bought {late:+.1f} m later ({hmed:.1f}→{lmed:.1f} m)"
                    sig.append((mag, f"Missed counter: {tx['name']} — high-EQS {why} in low-EQS games "
                                     f"({', '.join(b for b in tx['counter_buckets'] if b != 'core_scaling_non_counter')})",
                                "counter_gap"))
            if r["lp"] - r["hp"] >= TRAP_PICK_GAP and r["ln"] >= TRAP_MIN_N:
                t = {"item": tx["name"], "slot": tx["slot_type"], "tier": tx["tier"], "low_pick": round(r["lp"], 2),
                     "high_pick": round(r["hp"], 2), "low_n": r["ln"], "low_med_min": round(lmed, 1) if lmed else None}
                out["trap_buys"].append(t)
                sig.append(((r["lp"] - r["hp"]) / TRAP_PICK_GAP, f"Trap buy: {tx['name']} ({tx['slot_type']} T{tx['tier']}) "
                            f"in {r['lp']:.0%} of low-EQS games vs {r['hp']:.0%} high (n{r['ln']})", "trap"))
        out["counter_gaps"].sort(key=lambda g: -(g["high_pick"] - g["low_pick"]))
        out["trap_buys"].sort(key=lambda g: -(g["low_pick"] - g["high_pick"]))
        if eng.spikes is not None:
            sp = eng.spikes.filter(pl.col("source") == "stage1")
            sh = sp.join(hi.select("match_id", "account_id"), on=["match_id", "account_id"])
            sl = sp.join(lo.select("match_id", "account_id"), on=["match_id", "account_id"])
            if sh.height >= FAIL_MIN_N and sl.height >= FAIL_MIN_N:
                cat = sh["primary_spike_cat"].drop_nulls().mode()
                cat = cat[0] if cat.len() else None
                col = f"spike_{cat}_s" if cat else "primary_spike_s"
                mh, ml = sh[col].median(), sl[col].median()
                never_l = float(sl[col].is_null().mean())
                never_h = float(sh[col].is_null().mean())
                out["spike"] = {"category": cat, "high_min": round(mh / 60, 1) if mh else None,
                                "low_min": round(ml / 60, 1) if ml else None,
                                "delay_min": round((ml - mh) / 60, 1) if mh and ml else None,
                                "low_never": round(never_l, 2), "high_never": round(never_h, 2)}
                dl = out["spike"]["delay_min"]
                if dl is not None and (dl >= 1.0 or never_l - never_h >= 0.15):
                    sig.append((max(dl / 2.0, (never_l - never_h) / 0.15),
                                f"4.8k {cat} spike {dl:+.1f} m later in low-EQS games ({mh / 60:.1f}→{ml / 60:.1f} m"
                                + (f"; {never_l:.0%} never reach it vs {never_h:.0%}" if never_l - never_h >= 0.1 else "")
                                + ")", "spike"))
    # Stage 2 behaviour
    ids = io.stage2_match_ids()
    deaths, dp = _load(OUT_DEATHS), _load(OUT_PLAYERS)
    if deaths is not None and dp is not None and ids:
        in2 = pl.col("match_id").is_in(list(ids))
        h2 = _band(allrows.filter(in2), pl.col("eqs") >= EQS_HIGH, k)
        l2 = _band(allrows.filter(in2), pl.col("eqs") <= EQS_LOW, k)
        s2 = {"n_high": h2.height, "n_low": l2.height}
        if h2.height >= FAIL_MIN_N and l2.height >= FAIL_MIN_N:
            key = ["match_id", "account_id"]
            cast = lambda r: r.select("match_id", pl.col("account_id").cast(pl.UInt32))  # noqa: E731
            dh, dl_ = deaths.join(cast(h2), on=key), deaths.join(cast(l2), on=key)
            ph_, pl_ = dp.join(cast(h2), on=key), dp.join(cast(l2), on=key)
            share = lambda d, e: float(d.filter(e).height / d.height) if d.height else None  # noqa: E731
            s2["deaths_per_game"] = [round(dh.height / h2.height, 2), round(dl_.height / l2.height, 2)]
            s2["outnumbered_death_share"] = [share(dh, pl.col("numbers") == "1v2_disadv"),
                                             share(dl_, pl.col("numbers") == "1v2_disadv")]
            s2["bad_zone_death_share"] = [share(dh, pl.col("bad_zone")), share(dl_, pl.col("bad_zone"))]
            s2["bad_zone_by_zone_low"] = ({z: round(n / dl_.height, 3) for z, n in
                                           dl_.filter("bad_zone")["zone"].value_counts().iter_rows()} if dl_.height else {})
            md = lambda d, c: (float(d[c].median()) if d.height and d[c].drop_nulls().len() else None)  # noqa: E731
            s2["nw_10m"] = [md(ph_, "nw_10m"), md(pl_, "nw_10m")]
            s2["t_ult_s"] = [md(ph_, "t_ult_s"), md(pl_, "t_ult_s")]
            if eng.play is not None:
                pp = eng.play.filter(pl.col("phase") == "all")
                s2["entry_delay_s"] = [md(pp.join(h2.select(key), on=key), "entry_delay_s"),
                                       md(pp.join(l2.select(key), on=key), "entry_delay_s")]
            if eng.enc is not None:
                def prem(r):
                    e = eng.enc.join(r.select(key), on=key).filter(
                        pl.col("fight_occurred") & (pl.col("initiator") == "a") & pl.col("enemy_ult_unlocked"))
                    return (float((~pl.Series(e["enemy_key_cd_used_30s"]).fill_null(False)).mean()) if e.height else None,
                            e.height)
                (a, na), (b, nb_) = prem(h2), prem(l2)
                s2["engages_into_unspent_key"] = [a, b]
                s2["engages_n"] = [na, nb_]
            for kk in list(s2):
                if isinstance(s2[kk], list):
                    s2[kk] = [round(x, 3) if isinstance(x, float) else x for x in s2[kk]]
            o, b = s2["outnumbered_death_share"], s2["bad_zone_death_share"]
            if o[0] is not None and o[1] is not None and o[1] - o[0] >= 0.08:
                sig.append(((o[1] - o[0]) / 0.1, f"Outnumbered deaths: {o[1]:.0%} of low-EQS deaths are 1v2_disadv vs "
                            f"{o[0]:.0%} for high-EQS ({s2['deaths_per_game'][1]} vs {s2['deaths_per_game'][0]} deaths/game)",
                            "outnumbered"))
            if b[0] is not None and b[1] is not None and b[1] - b[0] >= 0.06:
                zs = ", ".join(f"{z} {v:.0%}" for z, v in sorted(s2["bad_zone_by_zone_low"].items(), key=lambda x: -x[1]))
                sig.append(((b[1] - b[0]) / 0.1, f"Bad-zone deaths: {b[1]:.0%} of low-EQS deaths at enemy Walker / "
                            f"Mid-Boss / leading-team Rift vs {b[0]:.0%} ({zs})", "bad_zone"))
            nw, tu = s2["nw_10m"], s2["t_ult_s"]
            if nw[0] and nw[1] and (nw[0] - nw[1]) / nw[0] >= 0.06:
                txt = f"Early economy: 10 m net worth {nw[1]:,.0f} vs {nw[0]:,.0f} ({(nw[1] - nw[0]) / nw[0]:+.0%})"
                if tu[0] and tu[1]:
                    txt += f"; 3.2k ult {tu[1] / 60:.1f} vs {tu[0] / 60:.1f} m"
                sig.append(((nw[0] - nw[1]) / nw[0] / 0.08, txt, "economy"))
            ed = s2.get("entry_delay_s")
            pk = s2.get("engages_into_unspent_key")
            if pk and pk[0] is not None and pk[1] is not None and pk[1] - pk[0] >= 0.06 and min(s2["engages_n"]) >= 10:
                txt = (f"Premature entry: {pk[1]:.0%} of low-EQS engages (post-ult enemies) start before the enemy's "
                       f"key ult/CC is spent vs {pk[0]:.0%}")
                if ed and ed[0] is not None and ed[1] is not None:
                    txt += f"; entry delay {ed[1]:.1f} vs {ed[0]:.1f} s"
                sig.append(((pk[1] - pk[0]) / 0.08, txt, "premature"))
            elif ed and ed[0] is not None and ed[1] is not None and ed[0] - ed[1] >= 2.0:
                sig.append(((ed[0] - ed[1]) / 2.0, f"Premature entry: low-EQS games enter fights after {ed[1]:.1f} s vs "
                            f"{ed[0]:.1f} s for high-EQS", "premature"))
        out["stage2"] = s2
    # high-EQS losses: how pros lose here
    if hl.height >= FAIL_MIN_N:
        tz = _teammate_z(eng.eqs, hl)
        td = tz.filter((pl.col("mates_low") >= TEAM_BAD_N) | (pl.col("mate_z_mean") < TEAM_BAD_MEAN))
        out["high_eqs_losses"] = {"n": hl.height, "team_diff_share": round(td.height / max(tz.height, 1), 3),
                                  "mate_z_mean": round(float(tz["mate_z_mean"].mean()), 2) if tz.height else None}
        if td.height / max(tz.height, 1) >= 0.5:
            sig.append((0.9, f"High-EQS losses here are mostly team diff: {td.height}/{tz.height} had ≥2 teammates at "
                             f"z ≤ −0.5 or a teammate mean < −0.35 — a good build still loses these", "team_diff"))
    seen, bullets = set(), []
    for mag, txt, kind in sorted(sig, key=lambda x: -x[0]):
        if mag < 1.0 and kind != "team_diff":
            continue
        if kind in ("counter_gap", "trap") and sum(1 for b in bullets if b["kind"] == kind) >= 2:
            continue
        bullets.append({"kind": kind, "magnitude": round(mag, 2), "text": txt})
        seen.add(kind)
        if len(bullets) >= 5:
            break
    out["bullets"] = bullets
    if lo.height < FAIL_MIN_N:
        out["suppressed"] = f"only {lo.height} similar low-EQS games (< {FAIL_MIN_N})"
    return out


# ── Part B: single-match autopsy ──────────────────────────────────────────────────────────────────────────────
def _lake_frames(match_id: int) -> dict[str, pl.DataFrame] | None:
    if match_id not in io.stage2_match_ids():
        return None
    return {t: io.stage2(t).filter(pl.col("match_id") == match_id)
            for t in ("matches", "state_1hz", "combat_events", "item_events")}


def estimate_eqs(fr: dict[str, pl.DataFrame]) -> pl.DataFrame:
    """Stage-1-formula EQS for a replay not in player_eqs: the five PPS rates z-scored against each hero's
    distribution in player_eqs (objective damage unknown → z 0; assists = damaged the victim ≤ 10 s before)."""
    st, cb = fr["state_1hz"], fr["combat_events"]
    dur = max(float(st["t_sec"].max()) / 60, 1.0)
    who = st.group_by("account_id").agg(hero_id=pl.col("hero_id").first(), team=pl.col("team").first(),
                                        nw=pl.col("net_worth").max())
    h = _hits(cb)
    dmg = h.group_by("attacker_id").agg(hd=pl.col("dmg").sum())
    k = cb.filter(pl.col("is_kill")).select(killer=pl.col("attacker_id").cast(pl.UInt32),
                                            victim=pl.col("victim_id").cast(pl.UInt32), t=pl.col("t_sec"))
    kills = k.group_by("killer").agg(kills=pl.len())
    deaths = k.group_by("victim").agg(deaths=pl.len())
    ast = (k.join(h.select(att="attacker_id", victim="victim_id", th="t_sec"), on="victim")
           .filter((pl.col("th") <= pl.col("t")) & (pl.col("th") >= pl.col("t") - 10) & (pl.col("att") != pl.col("killer")))
           .select("att", "victim", "t").unique().group_by("att").agg(assists=pl.len()))
    p = (who.with_columns(pl.col("account_id").cast(pl.UInt32))
         .join(dmg, left_on="account_id", right_on="attacker_id", how="left")
         .join(kills, left_on="account_id", right_on="killer", how="left")
         .join(deaths, left_on="account_id", right_on="victim", how="left")
         .join(ast, left_on="account_id", right_on="att", how="left").fill_null(0))
    p = p.with_columns(team_kills=pl.col("kills").sum().over("team")).with_columns(
        souls_pm=pl.col("nw") / dur, hero_dmg_pm=pl.col("hd") / dur, deaths_pm=pl.col("deaths") / dur,
        kill_participation=pl.when(pl.col("team_kills") > 0)
        .then((pl.col("kills") + pl.col("assists")) / pl.col("team_kills")).otherwise(0.0))
    ref = pl.read_parquet(C.ANALYSIS / "player_eqs.parquet")
    cols = ("souls_pm", "hero_dmg_pm", "kill_participation", "deaths_pm")
    st_ = ref.group_by("hero_id").agg(*[pl.col(c).mean().alias(f"{c}_mu") for c in cols],
                                      *[pl.col(c).std().alias(f"{c}_sd") for c in cols],
                                      pps_mu=pl.col("pps").mean(), pps_sd=pl.col("pps").std())
    p = p.with_columns(pl.col("hero_id").cast(st_["hero_id"].dtype)).join(st_, on="hero_id", how="left")
    zs = [((pl.col(c) - pl.col(f"{c}_mu")) / pl.col(f"{c}_sd")) * (-1 if c == "deaths_pm" else 1) for c in cols]
    p = p.with_columns(pps=(pl.sum_horizontal(zs) + 0.0) / 5)      # objective-damage z = 0
    p = p.with_columns(eqs=((pl.col("pps") - pl.col("pps_mu")) / pl.col("pps_sd")).map_elements(
        ND.cdf, return_dtype=pl.Float64))
    return p.select("account_id", "hero_id", "team", "eqs")


def _winner(fr) -> int | None:
    m = fr.get("matches")
    if m is not None and m.height and m["winning_team"][0] is not None:
        return int(m["winning_team"][0])
    oe = fr.get("objective_events")
    if oe is not None and oe.height:
        p = oe.filter(pl.col("event") == "patron_destroyed")
        if p.height and p["team"][0] is not None:
            t = int(p["team"][0])
            t = t - 2 if t >= 2 else t
            return 1 - t
    return None


def classify(won: bool | None, z: float | None, mates_z: list[float], curve: pl.DataFrame | None, team: int,
             deaths: pl.DataFrame | None, richest: set[int], acc: int) -> dict:
    mates_low = sum(1 for x in mates_z if x <= Z_LOW)
    mate_mean = float(np.mean(mates_z)) if mates_z else None
    out = {"won": won, "player_eqs_z": round(z, 2) if z is not None else None, "mates_low": mates_low,
           "mate_z_mean": round(mate_mean, 2) if mate_mean is not None else None}
    lead = None
    if curve is not None and curve.height:
        c = curve.with_columns(diff=(pl.col("nw0") - pl.col("nw1")) * (1 if team == 0 else -1),
                               enemy=pl.col("nw1") if team == 0 else pl.col("nw0")).with_columns(
            lead_pct=pl.col("diff") / pl.col("enemy").clip(lower_bound=1))
        late = c.filter(pl.col("t") >= LEAD_FROM_S)
        lead = {"max_lead_pct_15m_plus": round(float(late["lead_pct"].max()), 3) if late.height else None,
                "t_max_lead": int(late.sort("lead_pct")["t"][-1]) if late.height else None}
        sw = c.select("t", "diff").with_columns(swing=pl.col("diff").shift(-SWING_S) - pl.col("diff"))
        if lead["t_max_lead"] is not None:
            sw2 = sw.filter(pl.col("t") >= lead["t_max_lead"] - SWING_S).drop_nulls("swing")
            if sw2.height:
                r = sw2.sort("swing").row(0, named=True)
                lead |= {"inflection_t": int(r["t"]), "inflection_end_t": int(r["t"]) + SWING_S,
                         "inflection_swing": int(r["swing"])}
        out["lead"] = lead
    if won is False and z is not None and z >= Z_HIGH and (mates_low >= TEAM_BAD_N or (mate_mean is not None and mate_mean < TEAM_BAD_MEAN)):
        cls = "good_game_team_diff"
    elif won is False and lead and (lead.get("max_lead_pct_15m_plus") or -1) >= LEAD_PCT:
        cls = "lead_throw"
    elif z is not None and z <= Z_LOW:
        cls = "personal_collapse"
    elif won is False:
        cls = "outscaled_or_wrong_tempo"
    elif won is True:
        cls = "won"
    else:
        cls = "outcome_unknown"
    out["class"] = cls
    if cls == "lead_throw" and deaths is not None and deaths.height and lead.get("inflection_t") is not None:
        a, b = lead["inflection_t"] - 30, lead["inflection_end_t"]
        w = deaths.filter((pl.col("t_sec") >= a) & (pl.col("t_sec") <= b) & (pl.col("team") == team))
        causes = []
        etr = w.filter((pl.col("rich_pct") > 0) & (pl.col("account_id").is_in(list(richest | {acc}))))
        for r in etr.iter_rows(named=True):
            causes.append({"cause": "eat_the_rich_death", "t": round(r["t_sec"]), "hero_id": r["hero_id"],
                           "rich_pct": round(r["rich_pct"], 3), "respawn_s": r["respawn_s"],
                           "text": f"{_mmss(r['t_sec'])} {'you' if r['account_id'] == acc else 'richest ally'} died "
                                   f"{r['rich_pct']:+.0%} richer than the enemy average (Eat-the-Rich extra respawn, "
                                   f"{r['respawn_s']:.0f} s)"})
        mb = w.filter((pl.col("zone") == "midboss") & (pl.col("team_lead_pct") > 0))
        if mb.height:
            causes.append({"cause": "midboss_throw", "t": round(mb["t_sec"][0]), "deaths": mb.height,
                           "lead_pct": round(float(mb["team_lead_pct"].max()), 3),
                           "text": f"{_mmss(mb['t_sec'][0])} {mb.height} team death(s) at Mid-Boss while leading "
                                   f"{mb['team_lead_pct'].max():+.0%}"
                                   + (" (≥ +15%: early Roar at 60% HP)" if mb["team_lead_pct"].max() >= MIDBOSS_LEAD_PCT else "")})
        bz = w.filter((pl.col("zone") == "enemy_walker") | ((pl.col("zone") == "rift_bridge") & (pl.col("team_nw_diff") > 0)))
        if bz.height:
            causes.append({"cause": "bad_zone_overextension", "t": round(bz["t_sec"][0]), "deaths": bz.height,
                           "text": f"{_mmss(bz['t_sec'][0])} {bz.height} team death(s) at "
                                   + "/".join(sorted(set(bz["zone"].to_list()))) + " while ahead"})
        out["throw_causes"] = causes
        out["inflection_team_deaths"] = w.height
    return out


def diagnose_frames(fr: dict[str, pl.DataFrame] | None, hero: int, match_id: int | None = None,
                    eqs_rows: pl.DataFrame | None = None) -> dict:
    """Autopsy of `hero` in one match. `fr` = Stage 2 frames (lake or a parsed replay) or None for a Stage-1-only
    match (then only item / economy / lobby pillars are available)."""
    from .decision import Engine, Query

    eng = Engine()
    names = eng.names
    eqs_all = eng.eqs
    s1 = None
    if fr is not None:
        st = fr["state_1hz"]
        me = st.filter(pl.col("hero_id") == hero).select("match_id", "account_id", "team").unique()
        if not me.height:
            raise SystemExit(f"{names.get(hero, hero)} is not in this match")
        mid, acc, team = (int(x) for x in me.row(0))
    else:
        s1 = io.stage1_players().filter((pl.col("match_id") == match_id) & (pl.col("hero_id") == hero))
        if not s1.height:
            raise SystemExit(f"{names.get(hero, hero)} is not in match {match_id}")
        mid, acc, team = int(match_id), int(s1["account_id"][0]), int(s1["team"][0])
    rows = eqs_all.filter(pl.col("match_id") == mid)
    if rows.height:
        lob = rows.select("account_id", "hero_id", "team", "eqs", "won")
        eqs_src = "player_eqs"
    else:
        lob = (eqs_rows if eqs_rows is not None else estimate_eqs(fr)).with_columns(won=pl.lit(None, pl.Boolean))
        eqs_src = "replay_estimate (Stage 1 formula, objective damage unknown)"
    lob = lob.with_columns(pl.col("account_id").cast(pl.UInt32))
    winner = _winner(fr) if fr is not None else None
    meq = lob.filter(pl.col("account_id") == acc)
    won = (bool(meq["won"][0]) if meq.height and meq["won"][0] is not None
           else (winner == team if winner is not None else None))
    z = eqs_z(meq["eqs"][0]) if meq.height else None
    mates = lob.filter((pl.col("team") == team) & (pl.col("account_id") != acc))
    mates_z = [eqs_z(e) for e in mates["eqs"].to_list() if e is not None]
    enemies = sorted(int(h) for h in lob.filter(pl.col("team") != team)["hero_id"].to_list())
    allies = sorted(int(h) for h in mates["hero_id"].to_list())

    deaths = curve = enc = None
    if fr is not None:
        st, cb, ie = fr["state_1hz"], fr["combat_events"], fr["item_events"]
        dt = _load(OUT_DEATHS)
        enc_all = eng.enc
        enc = enc_all.filter(pl.col("match_id") == mid) if enc_all is not None else None
        if enc is None or not enc.height:
            from . import telemetry as TL
            _, enc = TL.playstyle_and_encounters(mid, st, cb, ie)
        deaths = (dt.filter(pl.col("match_id") == mid) if dt is not None and dt.filter(pl.col("match_id") == mid).height
                  else death_table(st, cb, enc))
        curve = team_curve(st)
        lane = _lane_opponents(st, acc, team)
    else:
        lane = [int(h) for h in (s1["lane_opp_hero_ids"][0] or [])]
    # richest ally at the inflection (for Eat-the-Rich)
    richest = set()
    if fr is not None:
        t_last = int(fr["state_1hz"]["t_sec"].max())
        snap = fr["state_1hz"].filter((pl.col("t_sec") == min(t_last, 1500)) & (pl.col("team") == team))
        if snap.height:
            richest = {int(snap.sort("net_worth")["account_id"][-1])}
    cls = classify(won, z, mates_z, curve, team, deaths, richest, acc)

    # peers: the hero's similar high-EQS games (this match excluded)
    gs = rows.filter(pl.col("account_id") == acc)["game_state_10m"]
    q = Query(hero=hero, enemies=enemies, lane=lane, allies=allies,
              state=(gs[0] if gs.len() and gs[0] else "even"))
    nb, meta = eng.neighbourhood(q)
    allrows = meta.pop("_all").filter(pl.col("match_id") != mid)
    k = FAIL_K_MAX
    peers = _band(allrows, pl.col("eqs") >= EQS_HIGH, k)
    ids2 = io.stage2_match_ids()
    peers2 = _band(allrows.filter(pl.col("match_id").is_in(list(ids2))), pl.col("eqs") >= EQS_HIGH, k)
    if peers2.height < FAIL_MIN_N:
        peers2 = _band(allrows.filter(pl.col("match_id").is_in(list(ids2))), pl.col("eqs") >= C.GOOD_EQS, k)
    key = ["match_id", "account_id"]
    p2k = peers2.select("match_id", pl.col("account_id").cast(pl.UInt32))
    anomalies: list[dict] = []

    def add(pillar, aid, score, text, ts=None, **kw):
        anomalies.append({"pillar": pillar, "id": aid, "score": round(float(score), 2), "text": text,
                          "ts": [int(round(x)) for x in (ts or [])], **kw})

    # Pillar 1 — lane & Boon curve
    dp = _load(OUT_PLAYERS)
    mine_dp = None
    if fr is not None:
        mine_dp = player_macro(fr["state_1hz"].filter(pl.col("match_id") == mid), deaths if deaths is not None else pl.DataFrame()) \
            .filter(pl.col("account_id") == acc)
        mine_dp = mine_dp.row(0, named=True) if mine_dp.height else None
    if mine_dp and dp is not None:
        pd2 = dp.join(p2k, on=key)
        for m in (5, 10):
            y = mine_dp.get(f"nw_{m}m")
            vals = pd2[f"nw_{m}m"].drop_nulls().to_list()
            if y is not None and len(vals) >= 3:
                med = float(np.median(vals))
                sc = _robust(y, vals, higher_bad=False)
                if sc >= 1.0 or (med and (med - y) / med >= 0.10):
                    add(1, f"P1.nw_{m}m", max(sc, (med - y) / med / 0.1), f"{m} m net worth {y:,} vs peer median "
                        f"{med:,.0f} ({(y - med) / med:+.0%})", [60 * m], you=y, peer=med)
        yu, vu = mine_dp.get("t_ult_s"), pd2["t_ult_s"].drop_nulls().to_list()
        if yu is not None and len(vu) >= 3 and yu - np.median(vu) >= 45:
            add(1, "P1.ult_delay", max(_robust(yu, vu, True), (yu - np.median(vu)) / 60),
                f"3.2k ult (Boon 7) unlocked {_mmss(yu)} vs peer median {_mmss(np.median(vu))} "
                f"({(yu - np.median(vu)) / 60:+.1f} m)", [yu])
        ed = deaths.filter((pl.col("account_id") == acc) & (pl.col("t_sec") < EARLY_S)) if deaths is not None else None
        if ed is not None and ed.height:
            pe = pd2["early_deaths"].to_list()
            fb = ed.filter("first_blood")
            pu = ed.filter("pre_ult_vs_ult")
            extra = (["first blood (175-soul swing)"] if fb.height else []) + \
                    ([f"{pu.height} died pre-ult to a post-3.2k killer"] if pu.height else [])
            sc = (ed.height - float(np.median(pe))) if pe else ed.height
            if sc >= 1 or fb.height or pu.height:
                add(1, "P1.early_deaths", sc + 0.5 * (fb.height + pu.height),
                    f"{ed.height} death(s) before 10:00 vs peer median {np.median(pe) if pe else 0:.0f}"
                    + (f" — {', '.join(extra)}" if extra else ""), ed["t_sec"].to_list()[:3])
    elif s1 is None and rows.height:
        pass
    if fr is None and rows.height:                             # Stage-1-only economy (owned-value proxy)
        y = rows.filter(pl.col("account_id") == acc)["nw_10m"][0]
        vals = peers["nw_10m"].drop_nulls().to_list()
        if y is not None and len(vals) >= 3 and _robust(y, vals, False) >= 1:
            add(1, "P1.nw_10m", _robust(y, vals, False), f"10 m owned value (Stage 1 proxy) {y:,} vs peer median "
                f"{np.median(vals):,.0f}", [600])

    # Pillar 2 — counters vs what actually hurt, 4.8k
    inv = _inventory(fr, mid, acc) if fr is not None else _inventory_s1(eng, mid)
    mine_inv = inv.filter(pl.col("account_id") == acc)
    bt = {int(i): float(t) for i, t in mine_inv.group_by("item_id").agg(t=pl.col("t_buy").min()).iter_rows()}
    t_end = float(fr["state_1hz"]["t_sec"].max()) if fr is not None else float(s1["duration_s"][0])
    hurt = []
    if fr is not None:
        hurt = incoming_profile(fr, acc, deaths)
    else:                                               # no replay: enemy threat priors stand in for incoming damage
        prof = {}
        for h in enemies:
            for ax, v in ((eng.threat.get(h) or {}).get("threat", {}) or {}).items():
                prof[(h, ax)] = v
        hurt = [{"hero_id": h, "hero": names.get(h, str(h)), "bucket": ax, "share": round(v, 2), "source": "prior"}
                for (h, ax), v in sorted(prof.items(), key=lambda x: -x[1])[:2]]
    top_b = [x["bucket"] for x in hurt[:2]]
    ph = eng._pick_table(peers, None).select("item_id", "pick", "t") if peers.height else None
    base = eng._pick_table(eng.eqs.filter((pl.col("hero_id") == hero) & pl.col("pool_tier").is_not_null()), None) \
        .select("item_id", base="pick")
    gaps = []
    if ph is not None:
        pt = ph.join(base, on="item_id", how="left").with_columns(lift=pl.col("pick") / pl.col("base").clip(lower_bound=0.02))
        for r in pt.iter_rows(named=True):
            tx = eng.tax.get(r["item_id"])
            if not tx or not tx["is_reactive_counter"] or not set(tx["counter_buckets"]) & set(top_b):
                continue
            if r["pick"] < GAP_PICK_MIN or r["lift"] < COUNTER_LIFT_MIN and r["pick"] < 0.4:
                continue
            med = float(np.median(r["t"])) / 60
            t = bt.get(r["item_id"])
            cover = next((eng.iname(i) for i, ti in bt.items() if i != r["item_id"] and ti / 60 <= med + LATE_COUNTER_MIN
                          and eng.tax.get(i, {}).get("is_reactive_counter")
                          and set(eng.tax[i]["counter_buckets"]) & set(tx["counter_buckets"]) & set(top_b)), None)
            if t is None and not cover and t_end / 60 > med + LATE_COUNTER_MIN:
                status = "skipped"
            elif t is not None and t / 60 > med + LATE_COUNTER_MIN:
                status = f"late {t / 60 - med:+.1f} m"
            else:
                continue
            target = next((x for x in hurt if x["bucket"] in tx["counter_buckets"]), hurt[0] if hurt else {})
            gaps.append({"item": tx["name"], "status": status, "peer_pick": round(r["pick"], 2),
                         "peer_med_min": round(med, 1), "you_min": round(t / 60, 1) if t is not None else None,
                         "vs": f"{target.get('hero', '?')} {target.get('bucket', '')}"})
            add(2, f"P2.counter.{tx['name'].replace(' ', '_')}", 1.0 + r["pick"] * 2,
                f"Counter {tx['name']} {status} (peers {r['pick']:.0%}, median {med:.1f} m) vs "
                f"{target.get('hero', '?')} {target.get('bucket', '')}", [t] if t else [60 * med])
    # off-target counter: answers only incoming-damage families that did not hurt you. Trait buckets (mobility,
    # sustain) count as on-target when an enemy is strong on that axis; anti-tank shred is never judged.
    wrong = []
    inc_b = {"gun_sustained", "melee_pressure", "spirit_burst", "spirit_tick_dot", "hard_cc_lockdown"}
    hurt_any = {x["bucket"] for x in hurt if x.get("share", 0) >= 0.10} | set(top_b)
    trait_hi = {ax for h in enemies for ax in ("mobility_airborne", "sustain_heal")
                if ((eng.threat.get(h) or {}).get("threat", {}) or {}).get(ax, 0) >= 0.5}
    for i, t in sorted(bt.items(), key=lambda x: x[1]):
        tx = eng.tax.get(i)
        if not tx or not tx["is_reactive_counter"] or not top_b:
            continue
        cb_ = set(tx["counter_buckets"]) - {"core_scaling_non_counter"}
        if cb_ and cb_ <= inc_b | {"mobility_airborne", "sustain_heal"} and not cb_ & (hurt_any | trait_hi):
            wrong.append({"item": tx["name"], "t": int(t), "counters": sorted(cb_), "hurt_by": sorted(hurt_any)})
    if wrong:
        w0 = wrong[0]
        add(2, "P2.wrong_family", 1.0 + 0.3 * len(wrong), f"Off-target counter(s): "
            + "; ".join(f"{w['item']} @{_mmss(w['t'])} answers {'/'.join(w['counters'])}" for w in wrong[:2])
            + f" while damage came from {', '.join(top_b)}", [w["t"] for w in wrong[:2]])
    dup = _ally_dupes(eng, inv, acc, team, lob)
    if dup:
        add(2, "P2.ally_dupe", 1.0 + 0.3 * len(dup), "Duplicated a teammate's counter family: "
            + "; ".join(f"{d['item']} @{_mmss(d['t'])} after {d['ally']}'s {d['ally_item']} ({d['family']})" for d in dup[:2]),
            [d["t"] for d in dup[:2]])
    spike = _spike_check(eng, inv, mine_inv, acc, peers)
    if spike and spike.get("delay_min") is not None and spike["delay_min"] >= 1.5:
        add(2, "P2.spike_delay", spike["delay_min"] / 1.5, f"4.8k {spike['category']} spike at "
            f"{spike['you_min'] if spike['you_min'] is not None else 'never'} m vs peer median {spike['peer_min']} m"
            + (f"; {spike['off_color_before']:,} souls off-color before it" if spike.get("off_color_before") else ""),
            [spike["you_min"] * 60] if spike.get("you_min") else [])

    # Pillar 3 — fight selection & positioning
    my_deaths = deaths.filter(pl.col("account_id") == acc) if deaths is not None else None
    lights = {}
    if my_deaths is not None and my_deaths.height:
        try:
            ea, _ = eng.traffic_light(Query(hero=hero, enemies=enemies), allrows)
            for r in ea:
                lights[r["enemy"]] = (r.get("1v1") or {}).get("light")
        except SystemExit:
            pass
        av = my_deaths.filter(pl.col("killer_hero_id").is_in(
            [h for h in enemies if lights.get(names.get(h)) == "RED"]))
        if av.height:
            add(3, "P3.avoid_deaths", 1.0 + 0.5 * av.height, f"{av.height} death(s) to Section-5 AVOID matchups: "
                + ", ".join(f"{_mmss(t)} {names.get(h, h)}" for t, h in av.select("t_sec", "killer_hero_id").iter_rows()),
                av["t_sec"].to_list()[:3])
        pk_d = _load(OUT_DEATHS)
        peer_d = pk_d.join(p2k, on=key) if pk_d is not None else None
        peer_games = max(peers2.height, 1)
        on = my_deaths.filter(pl.col("numbers") == "1v2_disadv")
        pon = (peer_d.filter(pl.col("numbers") == "1v2_disadv").height / peer_games) if peer_d is not None else 0
        if on.height and on.height - pon >= 1:
            add(3, "P3.outnumbered", on.height - pon, f"{on.height} outnumbered (1v2_disadv) death(s) vs peer "
                f"{pon:.1f}/game: " + ", ".join(f"{_mmss(t)} (ally {d:.0f} m)" if d is not None else _mmss(t)
                                                for t, d in on.select("t_sec", "ally_dist_m").iter_rows()),
                on["t_sec"].to_list()[:3])
        bz = my_deaths.filter("bad_zone")
        pbz = (peer_d.filter("bad_zone").height / peer_games) if peer_d is not None else 0
        if bz.height and bz.height - pbz >= 1:
            add(3, "P3.bad_zone", bz.height - pbz, f"{bz.height} death(s) in bad zones vs peer {pbz:.1f}/game: "
                + ", ".join(f"{_mmss(t)} {zn}" for t, zn in bz.select("t_sec", "zone").iter_rows()), bz["t_sec"].to_list()[:3])
    if enc is not None and enc.height:
        def prem(e):
            e = e.filter(pl.col("fight_occurred") & (pl.col("initiator") == "a") & pl.col("enemy_ult_unlocked"))
            return (float((~e["enemy_key_cd_used_30s"].fill_null(False)).mean()) if e.height else None), e.height
        y, ny = prem(enc.filter(pl.col("account_id").cast(pl.UInt32) == acc))
        pe = eng.enc.join(peers2.select(key), on=key) if eng.enc is not None else None
        pv, npv = prem(pe) if pe is not None else (None, 0)
        if y is not None and pv is not None and ny >= 5 and y - pv >= 0.1:
            add(3, "P3.premature", (y - pv) / 0.1, f"{y:.0%} of your {ny} engages vs post-ult enemies started before "
                f"their key ult/CC was spent vs peers {pv:.0%}")

    # Pillar 4 — farming & objectives
    if fr is not None:
        from . import farming as F
        fp = F.player_farming(fr["state_1hz"].filter(pl.col("match_id") == mid),
                              fr["combat_events"].filter(pl.col("match_id") == mid)).filter(
            pl.col("account_id").cast(pl.UInt32) == acc)
        fpl = _load(F.OUT_PLAYERS)
        if fp.height and fpl is not None:
            y = fp.row(0, named=True)
            pf = fpl.with_columns(pl.col("account_id").cast(pl.UInt32)).join(p2k, on=key)
            yi = (y.get("idle_min_0_10") or 0) + (y.get("idle_min_10_20") or 0)
            pi = (pf["idle_min_0_10"].fill_null(0) + pf["idle_min_10_20"].fill_null(0)).to_list()
            if _robust(yi, pi, True) >= 1:
                add(4, "P4.idle", _robust(yi, pi, True), f"{yi * 60:.0f} s idle (alive, out of combat, no souls) in "
                    f"0–20 m vs peer median {np.median(pi) * 60:.0f} s")
            yc, pc = y.get("crowd30_2p"), pf["crowd30_2p"].drop_nulls().to_list()
            if yc is not None and _robust(yc, pc, True) >= 1 and yc >= 0.12:
                add(4, "P4.crowding", _robust(yc, pc, True), f"{yc:.0%} of on-lane free time after 10 m shared 3-way "
                    f"(36% soul split) vs peer median {np.median(pc):.0%}")
    rk = rows.filter(pl.col("account_id") == acc)["team_nw_rank_15m"] if rows.height else None
    if rk is not None and rk.len() and rk[0] is not None:
        prk = peers["team_nw_rank_15m"].drop_nulls().to_list()
        if prk and abs(rk[0] - np.median(prk)) >= 2:
            add(4, "P4.pos_mismatch", abs(rk[0] - np.median(prk)) / 2, f"Pos {rk[0]} at 15 m vs peers' typical Pos "
                f"{np.median(prk):.0f} — {'starved of farm' if rk[0] > np.median(prk) else 'took farm from cores'}", [900])
        yo = rows.filter(pl.col("account_id") == acc)["obj_dmg_pm"][0]
        po = peers["obj_dmg_pm"].drop_nulls().to_list()
        if yo is not None and _robust(yo, po, False) >= 1:
            add(4, "P4.objective_dmg", _robust(yo, po, False), f"Objective damage {yo:.0f}/min vs peer median "
                f"{np.median(po):.0f}/min (missing objective bounty share)")
    oe = fr.get("objective_events") if fr is not None else None
    if oe is not None and oe.height:
        miss = _objective_absence(fr, oe, acc, team)
        if miss and miss["absent"] >= 2:
            add(4, "P4.objective_absence", miss["absent"] / 2, f"Absent (> 40 m) from {miss['absent']}/{miss['n']} enemy "
                f"objective takedowns: " + ", ".join(_mmss(t) for t in miss["ts"][:3]), miss["ts"][:3])

    # Pillar 5 — inflection / throw moments
    if my_deaths is not None and my_deaths.height:
        md = my_deaths.with_columns(impact=pl.col("respawn_s").fill_null(0) / 10
                                    - pl.col("swing_90").fill_null(0) / 1000).sort("impact", descending=True)
        for r in md.head(2).iter_rows(named=True):
            rich = f", {r['rich_pct']:+.0%} vs enemy avg (Eat-the-Rich)" if (r["rich_pct"] or 0) > 0 else ""
            add(5, f"P5.death_{int(r['t_sec'])}", 0.8 + max(0.0, -(r["swing_90"] or 0)) / 3000,
                f"{_mmss(r['t_sec'])} death to {names.get(r['killer_hero_id'], 'non-hero')} at {r['zone']} — "
                f"{r['respawn_s']:.0f} s respawn{rich}; team swing next 90 s {r['swing_90']:+,.0f}" if r["swing_90"] is not None
                else f"{_mmss(r['t_sec'])} death — {r['respawn_s']:.0f} s respawn{rich}", [r["t_sec"]])

    # Pillar 6 — lobby context
    ctx = {"teammates": [{"hero": names.get(int(h), str(h)), "eqs": round(float(e), 3), "z": round(eqs_z(e), 2)}
                         for h, e in mates.select("hero_id", "eqs").iter_rows() if e is not None],
           "enemies": [names.get(h, str(h)) for h in enemies], "lane_opponents": [names.get(h, str(h)) for h in lane]}
    if fr is not None:
        st = fr["state_1hz"]
        sb = {}
        for m in (10, 15, 20):
            s = st.filter(pl.col("t_sec") == 60 * m)
            if not s.height:
                continue
            avg = float(s["net_worth"].mean())
            e = s.filter(pl.col("team") != team).sort("net_worth")
            if e.height:
                r = e.row(-1, named=True)
                sb[f"{m}m"] = {"hero": names.get(int(r["hero_id"]), str(r["hero_id"])),
                               "lead_vs_lobby": round(r["net_worth"] / avg - 1, 3),
                               "your_lane": int(r["hero_id"]) in lane}
        ctx["enemy_snowball"] = sb
    if cls["class"] == "good_game_team_diff":
        bad = [m for m in ctx["teammates"] if m["z"] <= Z_LOW]
        add(6, "P6.team_diff", 2.0, f"Teammates at z ≤ −0.5: {', '.join(f'{m['hero']} ({m['z']:+.1f})' for m in bad) or '-'}"
            f"; mean teammate z {cls['mate_z_mean']:+.2f}")
    sn = ctx.get("enemy_snowball", {}).get("20m") or ctx.get("enemy_snowball", {}).get("15m")
    if sn and sn["lead_vs_lobby"] >= 0.25:
        add(6, "P6.snowball", sn["lead_vs_lobby"] / 0.25, f"{sn['hero']} snowballed to {sn['lead_vs_lobby']:+.0%} vs lobby "
            f"average ({'your lane' if sn['your_lane'] else 'another lane'})")

    ranked = sorted(anomalies, key=lambda a: -a["score"])
    top = [a for a in ranked if a["score"] >= 0.8][:5] or ranked[:3]
    death_rows = []
    if my_deaths is not None:
        for r in my_deaths.sort("t_sec").iter_rows(named=True):
            death_rows.append({"t": round(r["t_sec"]), "mmss": _mmss(r["t_sec"]),
                               "killer": names.get(r["killer_hero_id"], "non-hero") if r["killer_hero_id"] is not None else "non-hero",
                               "zone": r["zone"], "numbers": r["numbers"],
                               "ally_dist_m": round(r["ally_dist_m"], 1) if r["ally_dist_m"] is not None else None,
                               "bucket": r["top_bucket"], "incoming_10s": int(r["incoming_10s"] or 0),
                               "rich_pct": round(r["rich_pct"], 3) if r["rich_pct"] is not None else None,
                               "respawn_s": r["respawn_s"], "swing_90": r["swing_90"]})
    return {"match_id": mid, "account_id": acc, "hero": names.get(hero, str(hero)), "team": team,
            "eqs": round(float(meq["eqs"][0]), 3) if meq.height else None, "eqs_source": eqs_src,
            "has_replay": fr is not None, "classification": cls, "root_causes": top, "all_checks": ranked,
            "incoming": hurt, "counter_gaps": gaps, "wrong_counters": wrong, "ally_dupes": dup, "spike": spike,
            "deaths": death_rows, "context": ctx, "lights_1v1": lights,
            "peers": {"high_eqs_similar": peers.height, "stage2_peers": peers2.height,
                      "nb_mean_sim": round(float(peers["sim"].mean()), 3) if peers.height else None}}


def _lane_opponents(st: pl.DataFrame, acc: int, team: int) -> list[int]:
    s = st.filter(pl.col("t_sec").is_between(90, 420) & pl.col("alive"))
    me = s.filter(pl.col("account_id") == acc).select("t_sec", "x", "y", "z")
    en = s.filter(pl.col("team") != team).select("t_sec", "hero_id", "x", "y", "z")
    d = me.join(en, on="t_sec", suffix="_e").with_columns(
        d=((pl.col("x").cast(pl.Float64) - pl.col("x_e")) ** 2 + (pl.col("y").cast(pl.Float64) - pl.col("y_e")) ** 2).sqrt())
    med = d.group_by("hero_id").agg(d=pl.col("d").median()).sort("d")
    return [int(h) for h, dd in med.head(2).iter_rows() if dd <= C.m(45)]


def incoming_profile(fr, acc: int, deaths: pl.DataFrame | None) -> list[dict]:
    """Top (enemy hero, bucket) by damage taken: 50% whole-match share + 50% share in the 10 s before deaths;
    hard-CC seconds credited to the attacker who hit in the prior 2 s become hard_cc_lockdown (1 s ≙ 100 dmg)."""
    from . import telemetry as TL

    st, cb = fr["state_1hz"], fr["combat_events"]
    h = _hits(cb).filter(pl.col("victim_id") == acc)
    hero_of = st.select(attacker_id=pl.col("account_id").cast(pl.UInt32), hero_id="hero_id").unique()
    h = h.join(hero_of, on="attacker_id", how="left")
    if not h.height:
        return []
    tot = h.group_by("hero_id", "bucket").agg(d=pl.col("dmg").sum())
    cc = TL._cc(st.filter(pl.col("account_id") == acc), h.select("attacker_id", "victim_id", "t_sec"))
    if cc.height:
        tot = pl.concat([tot, cc.join(hero_of, on="attacker_id").select(
            "hero_id", bucket=pl.lit("hard_cc_lockdown"), d=(pl.col("cc_s") * 100).cast(tot["d"].dtype))])
    tot = tot.with_columns(share=pl.col("d") / pl.col("d").sum())
    if deaths is not None and deaths.height:
        dts = deaths.filter(pl.col("account_id") == acc)["t_sec"].to_list()
        if dts:
            m = pl.any_horizontal([(pl.col("t_sec") >= t - 10) & (pl.col("t_sec") <= t) for t in dts])
            dw = h.filter(m).group_by("hero_id", "bucket").agg(dd=pl.col("dmg").sum())
            tot = tot.join(dw, on=["hero_id", "bucket"], how="left").with_columns(
                dshare=pl.col("dd").fill_null(0) / max(float(dw["dd"].sum()), 1.0))
    if "dshare" not in tot.columns:
        tot = tot.with_columns(dshare=pl.lit(0.0))
    tot = tot.with_columns(score=0.5 * pl.col("share") + 0.5 * pl.col("dshare")).sort("score", descending=True)
    names = io.hero_names()
    return [{"hero_id": int(r["hero_id"]), "hero": names.get(int(r["hero_id"]), str(r["hero_id"])), "bucket": r["bucket"],
             "share": round(r["share"], 3), "death_window_share": round(r["dshare"], 3), "source": "replay"}
            for r in tot.head(4).iter_rows(named=True)]


def _inventory(fr, mid: int, acc: int) -> pl.DataFrame:
    ie = fr["item_events"].filter(pl.col("match_id") == mid)
    acq = ie.filter(pl.col("action").is_in(list(IS.ACQUIRE))).select(
        pl.col("account_id").cast(pl.UInt32), "item_id", t_buy=pl.col("t_sec").cast(pl.Float64))
    rem = ie.filter(pl.col("action").is_in(list(IS.REMOVE))).select(
        pl.col("account_id").cast(pl.UInt32), "item_id", t_gone=pl.col("t_sec").cast(pl.Float64)).sort("t_gone")
    acq = acq.sort("t_buy").join_asof(rem, left_on="t_buy", right_on="t_gone", by=["account_id", "item_id"],
                                      strategy="forward", check_sortedness=False)
    return acq


def _inventory_s1(eng, mid: int) -> pl.DataFrame:
    b = eng.buys.filter(pl.col("match_id") == mid)
    return b.select(pl.col("account_id").cast(pl.UInt32), "item_id", t_buy=pl.col("t_buy").cast(pl.Float64),
                    t_gone=pl.col("t_gone").cast(pl.Float64))


def _ally_dupes(eng, inv: pl.DataFrame, acc: int, team: int, lob: pl.DataFrame) -> list[dict]:
    mates = {int(a): int(h) for a, h, t in lob.select("account_id", "hero_id", "team").iter_rows() if t == team and a != acc}
    mine = inv.filter(pl.col("account_id") == acc)
    other = inv.filter(pl.col("account_id").is_in(list(mates)))
    out = []
    for i, t in mine.select("item_id", "t_buy").iter_rows():
        tx = eng.tax.get(int(i))
        if not tx or not tx.get("team_redundancy"):
            continue
        fam = tx["team_redundancy"]
        cb_ = set(tx["counter_buckets"]) - {"core_scaling_non_counter"}
        for a, j, ta, tg in other.select("account_id", "item_id", "t_buy", "t_gone").iter_rows():
            tj = eng.tax.get(int(j))
            if not tj or ta > t or (tg is not None and tg <= t):
                continue
            if j == i or (tj.get("team_redundancy") == fam and set(tj["counter_buckets"]) & cb_):
                out.append({"item": tx["name"], "t": int(t), "ally": eng.hname(mates[int(a)]), "ally_item": tj["name"],
                            "family": fam})
                break
    return out


def _spike_check(eng, inv, mine_inv, acc, peers) -> dict | None:
    meta = eng.meta
    ev = pl.concat([mine_inv.select("account_id", "item_id", t="t_buy", kind=pl.lit("acq")),
                    mine_inv.filter(pl.col("t_gone").is_not_null()).select("account_id", "item_id", t="t_gone",
                                                                           kind=pl.lit("rem"))])
    ev = ev.with_columns(match_id=pl.lit(0, pl.UInt64), hero_id=pl.lit(0, pl.UInt8), team=pl.lit(0, pl.Int8))
    sp = IS.spend_table("me", ev)
    mine = IS.spike_timing(sp) if sp.height else pl.DataFrame()
    if eng.spikes is None:
        return None
    ps = eng.spikes.filter(pl.col("source") == "stage1").join(peers.select("match_id", "account_id"),
                                                              on=["match_id", "account_id"])
    cat = ps["primary_spike_cat"].drop_nulls().mode()
    if not cat.len():
        return None
    cat = cat[0]
    pm = ps[f"spike_{cat}_s"].median()
    ys = mine[f"spike_{cat}_s"][0] if mine.height and f"spike_{cat}_s" in mine.columns else None
    cut = ys if ys is not None else (pm or 0)
    off = sum(meta.get(int(i), {}).get("cost", 0) for i, t in mine_inv.select("item_id", "t_buy").iter_rows()
              if t <= cut and meta.get(int(i), {}).get("slot") not in (cat, None))
    return {"category": cat, "peer_min": round(pm / 60, 1) if pm else None,
            "you_min": round(ys / 60, 1) if ys is not None else None,
            "delay_min": round(((ys if ys is not None else float(mine_inv["t_buy"].max() or 0) + 300) - pm) / 60, 1) if pm else None,
            "off_color_before": int(off)}


def _objective_absence(fr, oe: pl.DataFrame, acc: int, team: int) -> dict | None:
    ob = oe.filter((pl.col("source") == "objectives") & pl.col("event").str.ends_with("_destroyed")
                   & pl.col("x").is_not_null())
    if not ob.height:
        return None
    ob = ob.with_columns(eteam=pl.when(pl.col("team") >= 2).then(pl.col("team") - 2).otherwise(pl.col("team")))
    ob = ob.filter(pl.col("eteam") != team)
    st = fr["state_1hz"].filter(pl.col("account_id") == acc)
    absent, ts = 0, []
    for t, x, y in ob.select("t_sec", "x", "y").iter_rows():
        s = st.filter(pl.col("t_sec") == int(t))
        if not s.height:
            continue
        r = s.row(0, named=True)
        if not r["alive"] or ((r["x"] - x) ** 2 + (r["y"] - y) ** 2) ** 0.5 > C.m(40):
            absent += 1
            ts.append(float(t))
    return {"n": ob.height, "absent": absent, "ts": ts}


def diagnose_match(match_id: int, hero: int) -> dict:
    return diagnose_frames(_lake_frames(match_id), hero, match_id=match_id)


# ── render ────────────────────────────────────────────────────────────────────────────────────────────────────
CLASS_TEXT = {
    "good_game_team_diff": "GOOD GAME, TEAM DIFF — you played well; the loss came from teammates / another lane. Keep the build.",
    "lead_throw": "LEAD THROW — your team held an 8%+ net-worth lead after 15:00 and lost it.",
    "personal_collapse": "PERSONAL COLLAPSE — your own metrics drove the result (EQS z ≤ −0.5).",
    "outscaled_or_wrong_tempo": "OUTSCALED / WRONG TEMPO — gradual macro / item / scaling bleed, no single throw.",
    "won": "WON", "outcome_unknown": "OUTCOME UNKNOWN (no winner in the data)",
}


def render(d: dict, con=None) -> None:
    from rich.console import Console
    from rich.table import Table
    con = con or Console()
    c = d["classification"]
    con.rule(f"[bold]Diagnosis · {d['hero']} · match {d['match_id']}[/]")
    won = {True: "won", False: "lost", None: "?"}[c["won"]]
    con.print(f"{won} · EQS {d['eqs']} (z {c['player_eqs_z']:+.2f}, {d['eqs_source']}) · teammates mean z "
              f"{c['mate_z_mean'] if c['mate_z_mean'] is not None else '-'}, {c['mates_low']} at ≤ −0.5 · peers: "
              f"{d['peers']['high_eqs_similar']} similar high-EQS ({d['peers']['stage2_peers']} replayed)"
              if c["player_eqs_z"] is not None else f"{won} · EQS n/a")
    col = {"good_game_team_diff": "green", "lead_throw": "yellow", "personal_collapse": "red"}.get(c["class"], "white")
    con.print(f"[bold {col}]{CLASS_TEXT.get(c['class'], c['class'])}[/]")
    ld = c.get("lead")
    if ld and ld.get("max_lead_pct_15m_plus") is not None:
        con.print(f"  max team lead after 15:00 {ld['max_lead_pct_15m_plus']:+.0%} @ {_mmss(ld['t_max_lead'])}"
                  + (f" · worst 120 s swing {_mmss(ld['inflection_t'])}–{_mmss(ld['inflection_end_t'])} "
                     f"({ld['inflection_swing']:+,} souls)" if ld.get("inflection_t") is not None
                     and ld["inflection_swing"] < 0 else ""))
    for x in c.get("throw_causes", []):
        con.print(f"  ⚠ {x['text']}")
    t = Table(title="Ranked root causes (vs similar high-EQS peers)")
    for h in ("#", "pillar", "score", "finding"):
        t.add_column(h)
    pil = {1: "Lane/Boon", 2: "Items/4.8k", 3: "Fights", 4: "Farm/Obj", 5: "Inflection", 6: "Lobby"}
    for i, a in enumerate(d["root_causes"], 1):
        t.add_row(str(i), pil[a["pillar"]], f"{a['score']:.1f}", a["text"])
    con.print(t)
    if d["incoming"]:
        con.print("What hurt you: " + " · ".join(f"{x['hero']} {x['bucket']} {x['share']:.0%}"
                                                 + (f" (death windows {x['death_window_share']:.0%})" if x.get('death_window_share') else "")
                                                 for x in d["incoming"][:3]))
    if d["deaths"]:
        t = Table(title="Deaths")
        for h in ("t", "killer", "zone", "numbers", "ally m", "last-10 s bucket", "dmg 10 s", "vs enemy avg", "respawn",
                  "team swing 90 s"):
            t.add_column(h)
        for r in d["deaths"]:
            t.add_row(r["mmss"], r["killer"], r["zone"] or "-", r["numbers"] or "-",
                      f"{r['ally_dist_m']:.0f}" if r["ally_dist_m"] is not None else "-", r["bucket"] or "-",
                      f"{r['incoming_10s']:,}", f"{r['rich_pct']:+.0%}" if r["rich_pct"] is not None else "-",
                      f"{r['respawn_s']:.0f} s" if r["respawn_s"] is not None else "-",
                      f"{r['swing_90']:+,.0f}" if r["swing_90"] is not None else "-")
        con.print(t)
    ctx = d["context"]
    con.print("Lobby: teammates " + ", ".join(f"{m['hero']} {m['z']:+.1f}" for m in ctx["teammates"])
              + (" · enemy snowball " + ", ".join(f"{k} {v['hero']} {v['lead_vs_lobby']:+.0%}"
                                                  + (" (your lane)" if v["your_lane"] else "")
                                                  for k, v in ctx.get("enemy_snowball", {}).items())
                 if ctx.get("enemy_snowball") else ""))


# ── Post-mortem evidence packets (harness subagents; no API calls) ─────────────────────────────────────────
PM_SCHEMA = {
    "match_id": "int (copy)", "account_id": "int (copy)",
    "primary_cause": "one FACT id from the packet (e.g. P2.counter.Spirit_Resilience) or the CLASS label",
    "secondary_causes": ["0-3 FACT ids from the packet"],
    "turning_point_ts": "int seconds: one of the packet's TIMESTAMPS, or null",
    "actionable_fix_next_game": "<= 300 chars; must cite at least one FACT id in [brackets]",
    "was_winnable_assessment": "one of: winnable | coinflip | not_winnable",
}
PM_INSTRUCTIONS = (
    "You are a Deadlock coach writing a grounded post-mortem from ONE Post-Mortem Evidence Packet per match. Use ONLY "
    "the facts in the packet: every cause you name must be one of its FACT ids (or its CLASS label), the turning "
    "point must be one of its TIMESTAMPS (or null), and the fix must cite at least one FACT id in [brackets]. Do not "
    "invent numbers, items, heroes or timings. was_winnable_assessment: winnable when the packet shows a lead or a "
    "fixable personal cause, not_winnable when CLASS is good_game_team_diff with no personal cause, else coinflip. "
    "Write ONLY a JSON array (one object per packet, same order) following OUTPUT_SCHEMA to RESULT_PATH with the "
    "Write tool. No prose in the file.")


def packet(d: dict) -> dict:
    c = d["classification"]
    facts = d["root_causes"][:5]
    ts = sorted({x for a in facts for x in a["ts"]} | {r["t"] for r in sorted(
        d["deaths"], key=lambda r: -(r["respawn_s"] or 0))[:3]}
        | ({c["lead"]["inflection_t"]} if c.get("lead") and c["lead"].get("inflection_t") is not None else set()))
    lines = [f"MATCH {d['match_id']} acct {d['account_id']} | {d['hero']} | "
             f"{'WON' if c['won'] else 'LOST' if c['won'] is False else 'outcome ?'} | EQS z {c['player_eqs_z']} "
             f"({d['eqs_source']}) | CLASS {c['class']}"]
    if c.get("lead") and c["lead"].get("max_lead_pct_15m_plus") is not None:
        ld = c["lead"]
        lines.append(f"LEAD max {ld['max_lead_pct_15m_plus']:+.0%} after 15:00; worst 120 s swing from "
                     f"{ld.get('inflection_t')} s ({ld.get('inflection_swing', 0):+,} souls)")
    for x in c.get("throw_causes", []):
        lines.append(f"THROW {x['cause']} @{x['t']} s: {x['text']}")
    lines.append("FACTS (id | pillar | score | finding):")
    lines += [f" - {a['id']} | P{a['pillar']} | {a['score']} | {a['text']}" for a in facts]
    top_d = sorted(d["deaths"], key=lambda r: -(r["respawn_s"] or 0))[:3]
    lines.append("TOP DEATHS (t s | killer | zone | numbers | ally m | last-10 s bucket | vs enemy avg):")
    lines += [f" - {r['t']} | {r['killer']} | {r['zone']} | {r['numbers']} | {r['ally_dist_m']} | {r['bucket']} | "
              f"{r['rich_pct']}" for r in top_d]
    if d["counter_gaps"]:
        lines.append("MISSING COUNTERS: " + "; ".join(f"{g['item']} {g['status']} (peers {g['peer_pick']:.0%}, "
                                                      f"{g['peer_med_min']} m) vs {g['vs']}" for g in d["counter_gaps"][:3]))
    lines.append("TEAMMATES EQS z: " + ", ".join(f"{m['hero']} {m['z']:+.1f}" for m in d["context"]["teammates"]))
    lines.append(f"TIMESTAMPS: {sorted(int(x) for x in ts)}")
    return {"match_id": d["match_id"], "account_id": d["account_id"], "hero": d["hero"], "class": c["class"],
            "fact_ids": [a["id"] for a in facts], "timestamps": sorted(int(x) for x in ts),
            "packet": "\n".join(lines)}


def export_postmortem(d: dict, model: str = "sonnet") -> Path:
    (JOB_DIR / "results").mkdir(parents=True, exist_ok=True)
    pk = packet(d)
    name = f"pm_{model}_{d['match_id']}_{d['account_id']}_{time.strftime('%Y%m%d%H%M%S')}.json"
    res = (JOB_DIR / "results" / name).resolve()
    io.write_json({"model": model, "instructions": PM_INSTRUCTIONS.replace("RESULT_PATH", str(res)),
                   "result_path": str(res), "OUTPUT_SCHEMA": PM_SCHEMA, "packets": [pk]}, JOB_DIR / name)
    return JOB_DIR / name


def _pm_validate(r: dict, pk: dict) -> tuple[dict | None, str | None]:
    try:
        if int(r["match_id"]) != pk["match_id"] or int(r["account_id"]) != pk["account_id"]:
            return None, "key mismatch"
        ok = set(pk["fact_ids"]) | {pk["class"]}
        if r.get("primary_cause") not in ok:
            return None, f"primary_cause {r.get('primary_cause')!r} not a packet fact"
        sec = r.get("secondary_causes") or []
        if not isinstance(sec, list) or len(sec) > 3 or any(s not in ok for s in sec):
            return None, "secondary_causes not packet facts"
        tp = r.get("turning_point_ts")
        if tp is not None and int(tp) not in pk["timestamps"]:
            return None, f"turning_point_ts {tp} not a packet timestamp"
        fix = str(r.get("actionable_fix_next_game") or "")
        if not fix or len(fix) > 320 or not any(f"[{f}]" in fix for f in ok):
            return None, "fix must cite a [FACT id] and be ≤ 300 chars"
        w = r.get("was_winnable_assessment")
        if w not in ("winnable", "coinflip", "not_winnable"):
            return None, f"was_winnable_assessment {w!r}"
        return {"match_id": pk["match_id"], "account_id": pk["account_id"], "hero": pk["hero"], "class": pk["class"],
                "primary_cause": r["primary_cause"], "secondary_causes": sec,
                "turning_point_ts": int(tp) if tp is not None else None, "actionable_fix_next_game": fix,
                "was_winnable_assessment": w}, None
    except (KeyError, TypeError, ValueError) as e:
        return None, f"type error {e}"


def ingest_postmortems(log=print) -> dict:
    rows, rejected, missing = [], {}, []
    for job in sorted(JOB_DIR.glob("pm_*.json")):
        res = JOB_DIR / "results" / job.name
        if not res.exists():
            missing.append(job.name)
            continue
        spec = json.loads(job.read_text())
        try:
            data = json.loads(res.read_text())
        except json.JSONDecodeError as e:
            rejected[job.name] = f"invalid json: {e}"
            continue
        for r, pk in zip(data if isinstance(data, list) else [], spec["packets"]):
            rec, why = _pm_validate(r, pk)
            if rec is None:
                rejected.setdefault(job.name, []).append(why)
                continue
            rows.append(rec | {"model": spec["model"], "job": job.name})
    new = pl.DataFrame(rows) if rows else None
    if new is not None:
        new = new.with_columns(ingested_at=pl.lit(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())))
        if OUT_PM.exists():
            new = pl.concat([pl.read_parquet(OUT_PM), new], how="diagonal_relaxed")
        new = new.unique(["match_id", "account_id"], keep="last")
        io.write_parquet(new, OUT_PM)
    rep = {"ingested_now": len(rows), "total": new.height if new is not None else 0, "awaiting_results": missing,
           "rejected": rejected}
    log(f"[postmortem] {rep}")
    return rep
