"""Single-replay self-diff: one player's match vs the high-EQS benchmarks of the same hero.

    uv run self_diff.py --replay ~/Downloads/12345678.dem --hero Dynamo
    uv run self_diff.py --match-id 147123456 --hero Shiv          # a match already in data/stage2
    uv run self_diff.py --replay x.dem --hero Victor --pos core --json

Read-only: the replay is parsed locally with the collector's own extractor (nothing is downloaded, nothing is written
to data/). Benchmarks come from data/analysis (run `uv run analyze.py all` first):

* soul pace 0–20 m      — net worth at 5/10/15/20 m vs high-EQS p25/p50/p75 of the hero (same Pos bucket);
* idle time / crowding  — idle minutes (alive, out of combat, no soul gain), longest idle streak, share of
                          out-of-combat lane time after 10 m with 2+ teammates within 30 / 45 m (3-way wave split);
* 4.8k timing           — when the first W/V/S category crossed 4,800 vs the matchup neighbourhood's primary spike;
* counter windows       — the Section 2 counters for the enemy comp: bought on time, late, or missed;
* fights                — 10 s trade efficiency (all / open map / objective zones), isolated deaths;
* diagnosis             — dlanalyze/diagnose.py autopsy (outcome class + ranked root causes); --no-diagnose skips it.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl
from rich.console import Console
from rich.table import Table

from dlanalyze import config as C
from dlanalyze import farming as F
from dlanalyze import gamedata as G
from dlanalyze import io
from dlanalyze import items_state as IS
from dlanalyze import telemetry as T

PACE_MIN = (5, 10, 15, 20)
LATE_TOL_MIN = 2.0          # a counter bought later than neighbourhood median + 2 m is "late"
COUNTER_STAPLE_PICK = 0.35  # untargeted counters still count when this share of the neighbourhood buys them
COUNTER_ROWS = 6
LANE_T = (90, 420)          # lane opponents: the two enemies closest on median during 1:30–7:00
LANE_MAX_M = 45
BENCH_MIN_N = 5


# ── loading ───────────────────────────────────────────────────────────────────────────────────────────────
def frames_from_replay(path: Path, cv: int) -> dict[str, pl.DataFrame]:
    import boon

    from dlcollect.modflags import build_flag_map
    from dlcollect.stage2 import MatchContext, extract

    items = io.items_json(cv)
    up = {int(k) for k, v in items.items() if v.get("type") == "upgrade"}
    demo = boon.Demo(str(path), preload=False)
    mid = int(demo.match_id or 0)
    ctx = MatchContext(match_id=mid, start_time=None, client_version=cv, avg_rank=None, duration_s=0,
                       winning_team=None, team_by_account={}, flag_map=build_flag_map(str(cv))[0],
                       upgrade_item_ids=up or None, data_version=str(cv))
    fr = extract(demo, ctx, macro=True)
    fr.pop("_diag", None)
    fr.pop("_macro_diag", None)
    return fr


def frames_from_lake(match_id: int) -> dict[str, pl.DataFrame]:
    out = {t: io.stage2(t).filter(pl.col("match_id") == match_id)
           for t in ("matches", "state_1hz", "combat_events", "item_events", "ability_events")}
    if not out["state_1hz"].height:
        raise SystemExit(f"match {match_id} is not in data/stage2 or data/dryrun/stage2")
    return out


# ── per-player metrics ────────────────────────────────────────────────────────────────────────────────────
def team_rank(st: pl.DataFrame, t: int) -> pl.DataFrame:
    s = st.filter(pl.col("t_sec") == t).select("account_id", "team", nw=pl.col("net_worth").cast(pl.Int64))
    return s.with_columns(rank=pl.col("nw").rank("ordinal", descending=True).over("team").cast(pl.Int8))


def lane_opponents(st: pl.DataFrame, acc: int, team: int) -> list[int]:
    s = st.filter(pl.col("t_sec").is_between(*LANE_T) & pl.col("alive"))
    me = s.filter(pl.col("account_id") == acc).select("t_sec", "x", "y", "z")
    en = s.filter(pl.col("team") != team).select("t_sec", "hero_id", "x", "y", "z")
    d = me.join(en, on="t_sec", suffix="_e").with_columns(
        d=((pl.col("x") - pl.col("x_e")) ** 2 + (pl.col("y") - pl.col("y_e")) ** 2
           + (pl.col("z") - pl.col("z_e")) ** 2).sqrt())
    med = d.group_by("hero_id").agg(d=pl.col("d").median()).sort("d")
    return [int(h) for h, dd in med.head(2).iter_rows() if dd <= C.m(LANE_MAX_M)]


def isolated_deaths(st: pl.DataFrame, cb: pl.DataFrame) -> pl.DataFrame:
    """Per (match, account): deaths and deaths with no alive teammate within ISOLATION_M one second before."""
    k = cb.filter(pl.col("is_kill") & pl.col("victim_id").is_not_null()).select(
        "match_id", account_id=pl.col("victim_id").cast(pl.UInt32), t=(pl.col("t_sec").floor() - 1).cast(pl.Int32))
    if not k.height:
        return pl.DataFrame(schema={"match_id": pl.UInt64, "account_id": pl.UInt32, "deaths": pl.UInt32,
                                    "isolated_deaths": pl.UInt32})
    pos = st.select("match_id", account_id=pl.col("account_id").cast(pl.UInt32), t=pl.col("t_sec").cast(pl.Int32),
                    team="team", alive="alive", x=pl.col("x").cast(pl.Float64), y=pl.col("y").cast(pl.Float64),
                    z=pl.col("z").cast(pl.Float64))
    me = k.join(pos, on=["match_id", "account_id", "t"])
    mates = pos.filter("alive")
    j = me.join(mates, on=["match_id", "t", "team"], suffix="_o").filter(pl.col("account_id") != pl.col("account_id_o"))
    j = j.with_columns(d=((pl.col("x") - pl.col("x_o")) ** 2 + (pl.col("y") - pl.col("y_o")) ** 2
                          + (pl.col("z") - pl.col("z_o")) ** 2).sqrt())
    near = j.group_by("match_id", "account_id", "t").agg(dmin=pl.col("d").min())
    me = me.join(near, on=["match_id", "account_id", "t"], how="left").with_columns(
        iso=pl.col("dmin").is_null() | (pl.col("dmin") > C.m(C.ISOLATION_M)))
    return me.group_by("match_id", "account_id").agg(deaths=pl.len(), isolated_deaths=pl.col("iso").sum())


def fight_summary(enc: pl.DataFrame) -> dict:
    f = enc.filter("fight_occurred")
    out = {"windows": enc.height, "fights": f.height,
           "engage_rate": round(float(enc["engaged"].mean()), 3) if enc.height else None,
           "trade": round(float(f["trade_eff_10s"].mean()), 3) if f.height else None, "by_zone": {}}
    for name, zs in (("open_map", ("open_map",)), ("objective", G.OBJECTIVE_ZONES)):
        z = f.filter(pl.col("fight_zone").is_in(list(zs)))
        out["by_zone"][name] = {"fights": z.height, "share": round(z.height / f.height, 3) if f.height else None,
                                "trade": round(float(z["trade_eff_10s"].mean()), 3) if z.height else None}
    return out


# ── benchmarks ────────────────────────────────────────────────────────────────────────────────────────────
def _good(hero: int, bucket: str | None) -> pl.DataFrame:
    e = pl.read_parquet(C.ANALYSIS / "player_eqs.parquet").filter(
        (pl.col("hero_id") == hero) & (pl.col("eqs") >= C.GOOD_EQS) & pl.col("pool_tier").is_not_null())
    if bucket and e.filter(pl.col("pos_bucket") == bucket).height >= BENCH_MIN_N:
        e = e.filter(pl.col("pos_bucket") == bucket)
    return e.select("match_id", "account_id")


def bench_fights(hero: int, bucket: str | None) -> dict | None:
    good = _good(hero, bucket)
    enc = pl.read_parquet(C.ANALYSIS / "encounters.parquet").join(good, on=["match_id", "account_id"])
    if not enc.height:
        return None
    out = fight_summary(enc)
    out["players"] = enc.select("match_id", "account_id").unique().height
    return out


def bench_isolated(hero: int, bucket: str | None) -> dict | None:
    good = _good(hero, bucket)
    ids = set(io.stage2_match_ids()) & set(good["match_id"].to_list())
    if not ids:
        return None
    st = io.stage2("state_1hz").filter(pl.col("match_id").is_in(list(ids)))
    cb = io.stage2("combat_events").filter(pl.col("match_id").is_in(list(ids)))
    d = isolated_deaths(st, cb).join(good.with_columns(pl.col("account_id").cast(pl.UInt32)),
                                     on=["match_id", "account_id"])
    if not d.height:
        return None
    return {"players": d.height, "deaths_median": float(d["deaths"].median()),
            "isolated_median": float(d["isolated_deaths"].median()),
            "isolated_share": round(float(d["isolated_deaths"].sum() / max(d["deaths"].sum(), 1)), 3)}


def bench_farming(hero: int, bucket: str) -> tuple[dict | None, str]:
    b = F.load()
    if b is None:
        return None, bucket
    for bk in (bucket, "all"):
        r = b.filter((pl.col("hero_id") == hero) & (pl.col("pos_bucket") == bk))
        if r.height and r["n"][0] >= BENCH_MIN_N:
            return r.row(0, named=True), bk
    return None, bucket


# ── diff ──────────────────────────────────────────────────────────────────────────────────────────────────
def diff(fr: dict[str, pl.DataFrame], hero: int, pos: str | None = None) -> dict:
    from dlanalyze.decision import Engine, Query

    names = io.hero_names()
    st, cb, ie = fr["state_1hz"], fr["combat_events"], fr["item_events"]
    me = st.filter(pl.col("hero_id") == hero).select("match_id", "account_id", "team").unique()
    if not me.height:
        have = sorted(names.get(int(h), str(h)) for h in st["hero_id"].unique().to_list())
        raise SystemExit(f"{names.get(hero, hero)} is not in this match; heroes: {', '.join(have)}")
    mid, acc, team = me.row(0)
    t_end = int(st["t_sec"].max())
    enemies = sorted(int(h) for h in st.filter(pl.col("team") != team)["hero_id"].unique().to_list())
    allies = sorted(int(h) for h in st.filter((pl.col("team") == team) & (pl.col("hero_id") != hero))["hero_id"]
                    .unique().to_list())
    lane = lane_opponents(st, acc, team)
    rk = {t: team_rank(st, t).filter(pl.col("account_id") == acc) for t in (600, 900)}
    rank15 = int(rk[900]["rank"][0]) if rk[900].height else None
    bucket = pos if pos in ("core", "utility") else ("core" if rank15 and rank15 <= 3 else "utility")
    out = {"match_id": mid, "account_id": acc, "hero": names.get(hero, str(hero)), "team": team,
           "duration_min": round(t_end / 60, 1), "enemies": [names.get(h, str(h)) for h in enemies],
           "allies": [names.get(h, str(h)) for h in allies], "lane_opponents": [names.get(h, str(h)) for h in lane],
           "team_nw_rank_10m": int(rk[600]["rank"][0]) if rk[600].height else None, "team_nw_rank_15m": rank15,
           "pos_bucket": bucket}

    # 1-2. soul pace, idle, crowding
    fp = F.player_farming(st, cb).filter(pl.col("account_id") == acc).row(0, named=True)
    fb, fbk = bench_farming(hero, bucket)
    out["benchmark_bucket"] = fbk
    q = lambda m, p: (round(fb[f"{m}__p{p}"], 2) if fb and fb.get(f"{m}__p{p}") is not None else None)  # noqa: E731
    pace = []
    for m in PACE_MIN:
        v = fp.get(f"nw_m{m}")
        p50 = q(f"nw_m{m}", 50)
        pace.append({"min": m, "you": v, "p25": q(f"nw_m{m}", 25), "p50": p50, "p75": q(f"nw_m{m}", 75),
                     "delta": int(round(v - p50)) if v is not None and p50 else None,
                     "delta_pct": round((v - p50) / p50, 3) if v is not None and p50 else None})
    out["soul_pace"] = {"benchmark_n": fb["n"] if fb else 0, "rows": pace}
    idle = []
    for key, label in (("idle_min_0_10", "idle min 0–10"), ("idle_min_10_20", "idle min 10–20"),
                       ("idle_max_streak_s", "longest idle streak s"),
                       ("crowd30_2p", "lane time w/ 2+ mates ≤30 m"), ("crowd45_2p", "lane time w/ 2+ mates ≤45 m"),
                       ("wave_share_30", "expected wave share")):
        v = fp.get(key)
        p50, p75 = q(key, 50), q(key, 75)
        worse = (v is not None and p75 is not None
                 and ((v < q(key, 25)) if key == "wave_share_30" and q(key, 25) is not None else (v > p75)))
        idle.append({"metric": key, "label": label, "you": round(v, 3) if v is not None else None, "p50": p50,
                     "p75": p75, "flag": bool(worse) if key != "wave_share_30" or q(key, 25) is not None else False})
    out["idle_crowding"] = idle

    # 3-4. 4.8k timing + counter windows (Section 2 for this comp)
    sp = IS.spend_table("stage2", IS.stage2_events(ie))
    mine = IS.spike_timing(sp).filter(pl.col("account_id") == acc) if sp.height else pl.DataFrame()
    eng = Engine()
    qy = Query(hero=hero, enemies=enemies, lane=lane, allies=allies)
    nb, meta = eng.neighbourhood(qy)
    allrows = meta.pop("_all")
    items, _ = eng.counter_items(nb, allrows, qy)
    guard = eng.shop_guardrails(nb, allrows, qy, items)
    prim = guard.get("primary_4800")
    yrow = mine.row(0, named=True) if mine.height else {}
    ycat = yrow.get("primary_spike_cat")
    ys = yrow.get("primary_spike_s")
    bench_cat = prim["category"] if prim else None
    ycat_s = yrow.get(f"spike_{bench_cat}_s") if bench_cat else None
    out["spike_4800"] = {
        "you_primary": ycat, "you_min": round(ys / 60, 1) if ys else None,
        "you_in_bench_category_min": round(ycat_s / 60, 1) if ycat_s else None,
        "bench_primary": bench_cat, "bench_median_min": prim["median_min"] if prim else None,
        "bench_share": prim["share"] if prim else None, "bench_scope": prim["scope"] if prim else None,
        "delta_min": (round(ycat_s / 60 - prim["median_min"], 1) if ycat_s and prim else None),
        "max_actives": yrow.get("max_actives"), "max_slots": yrow.get("max_slots")}
    buys = (ie.filter((pl.col("account_id") == acc) & pl.col("action").is_in(["buy", "upgrade"]))
            .group_by("item_id").agg(t=pl.col("t_sec").min()))
    bt = {int(i): float(t) for i, t in buys.iter_rows()}
    cw = []
    # a counter window = a Section 2 counter that is targeted ([attr]/[prior]) or a neighbourhood staple
    for r in [r for r in items if r["targets"] or r["nb_pick"] >= COUNTER_STAPLE_PICK][:COUNTER_ROWS]:
        med = r.get("median_min")
        t = bt.get(int(r["item_id"]))
        cover = None
        if t is None and r["counters"]:         # same counter bucket bought by the window: covered
            dl = (med + LATE_TOL_MIN) * 60 if med is not None else t_end
            cover = next((eng.iname(i) for i, ti in sorted(bt.items(), key=lambda x: x[1])
                          if ti <= dl and i != r["item_id"]
                          and set(eng.tax.get(i, {}).get("counter_buckets") or []) & set(r["counters"])), None)
        if t is not None:
            status = "on time" if med is None or t / 60 <= med + LATE_TOL_MIN else f"late +{t / 60 - med:.1f} m"
        elif cover:
            status = f"covered by {cover}"
        else:
            status = "missed" if med is not None and t_end / 60 > med + LATE_TOL_MIN else "not reached"
        cw.append({"item": r["item"], "counters": r["counters"], "targets": r["targets"], "nb_pick": r["nb_pick"],
                   "median_min": med, "you_min": round(t / 60, 1) if t is not None else None, "status": status})
    out["counter_windows"] = {"neighbourhood_n": meta.get("neighbourhood"), "rows": cw}

    # 5. fights: trade efficiency, zones, isolated deaths
    _, enc = T.playstyle_and_encounters(mid, st, cb, ie)
    mine_enc = enc.filter(pl.col("account_id") == acc) if enc.height else enc
    out["fights"] = {"you": fight_summary(mine_enc) if mine_enc.height else None,
                     "bench": bench_fights(hero, bucket)}
    iso = isolated_deaths(st, cb).filter(pl.col("account_id") == acc)
    out["isolated_deaths"] = {"you": {"deaths": int(iso["deaths"][0]) if iso.height else 0,
                                      "isolated": int(iso["isolated_deaths"][0]) if iso.height else 0},
                              "bench": bench_isolated(hero, bucket)}
    # soul sources (only for replays parsed here: needs the opt-in macro tables; no benchmark yet)
    se = fr.get("soul_events")
    if se is not None and se.height:
        s = se.filter(pl.col("account_id") == acc)
        tt = s.filter(pl.col("t_sec") <= 1200)["t_sec"].max()
        if tt is not None:
            s = s.filter(pl.col("t_sec") == tt).filter(pl.col("gold") > 0).sort("gold", descending=True)
            tot = max(int(s["gold"].sum()), 1)
            out["soul_sources"] = {"at_min": round(tt / 60, 1),
                                   "rows": [{"source": n.removeprefix("k_e"), "souls": int(g), "share": round(g / tot, 3)}
                                            for n, g in s.select("source_name", "gold").iter_rows()]}
    out["takeaways"] = takeaways(out)
    return out


def takeaways(d: dict) -> list[str]:
    t = []
    p20 = next((r for r in d["soul_pace"]["rows"] if r["min"] == 20 and r["delta_pct"] is not None), None) or \
        next((r for r in reversed(d["soul_pace"]["rows"]) if r["delta_pct"] is not None), None)
    if p20 and p20["delta_pct"] <= -0.10:
        t.append(f"Soul pace {p20['delta_pct']:+.0%} vs high-EQS median at {p20['min']} m ({p20['delta']:+,} souls).")
    for r in d["idle_crowding"]:
        if r["flag"]:
            t.append(f"{r['label']}: {r['you']} (high-EQS p75 {r['p75']}).")
    s = d["spike_4800"]
    if s["delta_min"] is not None and s["delta_min"] > 2:
        t.append(f"4.8k {s['bench_primary']} spike {s['delta_min']:+.1f} m later than the matchup median "
                 f"({s['bench_median_min']} m).")
    elif s["bench_primary"] and s["you_in_bench_category_min"] is None:
        t.append(f"Never reached the 4.8k {s['bench_primary']} spike the matchup neighbourhood builds toward.")
    for r in d["counter_windows"]["rows"]:
        if r["status"] == "missed" or r["status"].startswith("late"):
            t.append(f"Counter {r['item']} {r['status']} (window ≈ {r['median_min']} m"
                     + (f", vs {', '.join(r['targets'][:2])}" if r["targets"] else "") + ").")
    y, b = d["fights"]["you"], d["fights"]["bench"]
    if y and b and y["trade"] is not None and b["trade"] is not None and y["fights"] >= 5 and y["trade"] < b["trade"] - 0.05:
        t.append(f"Fight trade {y['trade']:.2f} vs high-EQS {b['trade']:.2f} over {y['fights']} fights.")
    if y and b:
        for z in ("open_map", "objective"):
            yz, bz = y["by_zone"][z], b["by_zone"][z]
            if yz["fights"] >= 4 and yz["trade"] is not None and bz["trade"] is not None and yz["trade"] < bz["trade"] - 0.08:
                t.append(f"{z.replace('_', ' ')} fights trade {yz['trade']:.2f} vs {bz['trade']:.2f} ({yz['fights']} fights).")
    i, ib = d["isolated_deaths"]["you"], d["isolated_deaths"]["bench"]
    if ib and i["isolated"] > max(ib["isolated_median"], 1):
        t.append(f"{i['isolated']} isolated deaths (no teammate ≤{C.ISOLATION_M} m) vs high-EQS median "
                 f"{ib['isolated_median']:.0f}.")
    return t or ["No gap larger than the thresholds — this game is within the high-EQS band on every tracked axis."]


# ── render ────────────────────────────────────────────────────────────────────────────────────────────────
def render(d: dict) -> None:
    con = Console()
    fmt = lambda v, f="{:,}": "-" if v is None else f.format(v)  # noqa: E731
    con.print(f"[bold]{d['hero']}[/] · match {d['match_id']} · {d['duration_min']} m · Pos {d['team_nw_rank_15m']} "
              f"at 15 m ({d['pos_bucket']}; benchmark bucket {d['benchmark_bucket']}) · lane vs "
              f"{', '.join(d['lane_opponents']) or '?'}")
    con.print(f"enemies: {', '.join(d['enemies'])} · allies: {', '.join(d['allies'])}")
    t = Table(title=f"Soul pace vs high-EQS {d['hero']} (n={d['soul_pace']['benchmark_n']})")
    for c in ("min", "you", "p25", "p50", "p75", "Δ vs p50"):
        t.add_column(c, justify="right")
    for r in d["soul_pace"]["rows"]:
        col = "red" if (r["delta_pct"] or 0) <= -0.10 else "green" if (r["delta_pct"] or 0) >= 0.05 else "white"
        t.add_row(str(r["min"]), fmt(r["you"]), fmt(r["p25"], "{:,.0f}"), fmt(r["p50"], "{:,.0f}"),
                  fmt(r["p75"], "{:,.0f}"),
                  f"[{col}]{fmt(r['delta'], '{:+,.0f}')} ({fmt(r['delta_pct'], '{:+.0%}')})[/]")
    con.print(t)
    t = Table(title="Idle time & wave crowding (after 10 m for crowding)")
    for c in ("metric", "you", "p50", "p75", ""):
        t.add_column(c, justify="right" if c not in ("metric", "") else "left")
    for r in d["idle_crowding"]:
        t.add_row(r["label"], fmt(r["you"], "{:.2f}"), fmt(r["p50"], "{:.2f}"), fmt(r["p75"], "{:.2f}"),
                  "[yellow]⚠[/]" if r["flag"] else "")
    con.print(t)
    s = d["spike_4800"]
    con.print(f"[bold]4.8k spike[/]: you {s['you_primary'] or 'never'} @ {fmt(s['you_min'])} m · matchup "
              f"{s['bench_primary'] or '?'} @ {fmt(s['bench_median_min'])} m ({fmt(s['bench_share'], '{:.0%}')}, "
              f"{s['bench_scope']}) · you in that category @ {fmt(s['you_in_bench_category_min'])} m "
              f"(Δ {fmt(s['delta_min'], '{:+.1f}')} m) · max actives {s['max_actives']}/4, max slots {s['max_slots']}")
    t = Table(title=f"Counter windows for this comp (neighbourhood n={d['counter_windows']['neighbourhood_n']})")
    for c in ("item", "vs", "nb pick", "window", "you", "status"):
        t.add_column(c)
    for r in d["counter_windows"]["rows"]:
        col = "green" if r["status"] == "on time" else "red" if r["status"] == "missed" else "yellow"
        t.add_row(r["item"], ", ".join(r["targets"][:2]) or "-", f"{r['nb_pick']:.0%}", fmt(r["median_min"], "{} m"),
                  fmt(r["you_min"], "{} m"), f"[{col}]{r['status']}[/]")
    con.print(t)
    y, b = d["fights"]["you"], d["fights"]["bench"]
    t = Table(title="Fights (10 s trade = your damage share; 0.5 = even)")
    for c in ("", "fights", "engage", "trade", "open-map trade (share)", "objective trade (share)"):
        t.add_column(c, justify="right")
    for lab, x in (("you", y), ("high-EQS", b)):
        if x:
            om, ob = x["by_zone"]["open_map"], x["by_zone"]["objective"]
            t.add_row(lab, str(x["fights"]), fmt(x["engage_rate"], "{:.0%}"), fmt(x["trade"], "{:.2f}"),
                      f"{fmt(om['trade'], '{:.2f}')} ({fmt(om['share'], '{:.0%}')})",
                      f"{fmt(ob['trade'], '{:.2f}')} ({fmt(ob['share'], '{:.0%}')})")
    con.print(t)
    i, ib = d["isolated_deaths"]["you"], d["isolated_deaths"]["bench"]
    con.print(f"[bold]Deaths[/]: {i['deaths']} ({i['isolated']} isolated, no teammate ≤{C.ISOLATION_M} m) · high-EQS "
              + (f"median {ib['deaths_median']:.0f} ({ib['isolated_median']:.0f} isolated, "
                 f"{ib['isolated_share']:.0%} of deaths)" if ib else "n/a"))
    if d.get("soul_sources"):
        ss = d["soul_sources"]
        con.print(f"[bold]Soul sources[/] at {ss['at_min']} m: "
                  + " · ".join(f"{r['source']} {r['share']:.0%}" for r in ss["rows"][:6]))
    con.print("[bold]Takeaways[/]")
    for x in d["takeaways"]:
        con.print(f"  • {x}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--replay", type=Path, help="local .dem (decompressed) to parse")
    src.add_argument("--match-id", type=int, help="a match already landed in data/stage2")
    ap.add_argument("--hero", required=True)
    ap.add_argument("--pos", choices=("core", "utility"), help="benchmark bucket (default: from 15 m team rank)")
    ap.add_argument("--cv", type=int, default=None, help="client version for item/modifier ids (default: latest)")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--no-diagnose", action="store_true", help="skip the loss / low-EQS autopsy")
    a = ap.parse_args(argv)
    hero = io.resolve_hero(a.hero)
    if a.replay:
        if not a.replay.exists():
            raise SystemExit(f"{a.replay} not found")
        fr = frames_from_replay(a.replay, a.cv or io.latest_cv())
    else:
        fr = frames_from_lake(a.match_id)
    d = diff(fr, hero, a.pos)
    if not a.no_diagnose:
        from dlanalyze import diagnose as D
        d["diagnosis"] = D.diagnose_frames(fr, hero, match_id=d["match_id"])
    if a.json:
        print(json.dumps(d, indent=1, default=str, ensure_ascii=False))
    else:
        render(d)
        if d.get("diagnosis"):
            from dlanalyze import diagnose as D
            D.render(d["diagnosis"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
