"""`analyze.py validate`: one-screen validation of the late-2026 modelling layer over the landed replays."""
from __future__ import annotations

import json

import numpy as np
import polars as pl

from . import config as C
from . import gamedata as G
from . import io
from . import items_state as IS
from . import scoring as S


def _items() -> dict:
    sp = IS.load()
    if sp is None:
        return {}
    s1, s2 = sp.filter(pl.col("source") == "stage1"), sp.filter(pl.col("source") == "stage2")
    cheap = s1.filter(pl.col("crosses_4800_spike"))
    return {"nw_check": IS.validate(s2), "s1_vs_s2": IS.cross_check(s1, s2),
            "crosses_4800_share": {"stage1": round(float(s1["crosses_4800_spike"].mean()), 4),
                                   "stage2": round(float(s2["crosses_4800_spike"].mean()), 4) if s2.height else None},
            "spike_buys_by_tier": {int(t): n for t, n in cheap["tier"].value_counts().sort("tier").iter_rows()},
            "actives_gt4_rows": int((s1["actives_after_buy"] > 4).sum()), "rows": s1.height}


def _zones() -> dict:
    e = pl.read_parquet(C.ANALYSIS / "encounters.parquet")
    z = lambda d: {k: round(n / d.height, 3) for k, n in d["fight_zone"].value_counts().sort("count", descending=True).iter_rows()}
    return {"windows": e.height, "share": z(e), "fights_share": z(e.filter("fight_occurred")),
            "by_phase": {ph: z(e.filter(pl.col("phase") == ph)) for ph in ("0-10", "10-20", "20+")}}


def _boon() -> dict:
    st = io.stage2("state_1hz")
    first = (st.filter(pl.col("net_worth") >= G.ULT_SOULS).group_by("match_id", "account_id")
             .agg(t=pl.col("t_sec").min()))
    e = pl.read_parquet(C.ANALYSIS / "encounters.parquet").filter(pl.col("t_sec") < 600)
    eq = pl.read_parquet(S.OUT).select("match_id", "account_id", "eqs")
    e = e.join(eq, on=["match_id", "account_id"]).filter(pl.col("eqs") >= C.GOOD_EQS)
    out = {"thresholds_souls": {"boon_7_ult": G.ULT_SOULS, "unlocks": list(G.unlock_souls())},
           "reach_3200_min": {"p25": round(float(first["t"].quantile(.25)) / 60, 2),
                              "median": round(float(first["t"].median()) / 60, 2),
                              "p75": round(float(first["t"].quantile(.75)) / 60, 2), "players": first.height}}
    for name, sub in (("pre_3200", e.filter(~pl.col("enemy_ult_unlocked"))), ("post_ult", e.filter(pl.col("enemy_ult_unlocked")))):
        f = sub.filter("fight_occurred")
        out[f"high_eqs_<10m_{name}"] = {"windows": sub.height, "eng": round(float(sub["engaged"].mean()), 3),
                                        "fights": f.height, "trade": round(float(f["trade_eff_10s"].mean()), 3)}
    return out


def _cooldown_rules(top: int = 10) -> dict:
    from .decision import Engine, Query
    eng = Engine()
    names = io.hero_names()
    heroes = sorted(eng.enc["hero_id"].unique().to_list())
    rules, near = [], []
    for h in heroes:
        q = Query(hero=h, enemies=[])
        e2 = eng.s2_encounters(q)
        if e2 is None or not e2.height:
            continue
        r, w = eng.cooldown_wait(e2, sorted(e2["enemy_hero_id"].unique().to_list()))
        rules += [x | {"pro_hero": names.get(h, str(h))} for x in r]
        near += [x | {"pro_hero": names.get(h, str(h))} for x in w if x["winning_engages"] >= 5]
    rules.sort(key=lambda x: -x["z"])
    near.sort(key=lambda x: -x["z"])
    fmt = lambda x: (f"{x['pro_hero']} vs {x['enemy']} {x['ability']} ({x['kind']}): {x['share_post_cast']:.0%} of "
                     f"winning engages ≤30 s post-cast vs {x['exposure']:.0%} exposure, lift {x['lift']}×, z {x['z']}, "
                     f"engage win rate {x['win_rate_post_cast']} post-cast vs {x['win_rate_other']}, n={x['winning_engages']}")
    return {"rules": len(rules), "top": [fmt(x) for x in rules[:top]],
            "closest_below_threshold": [fmt(x) for x in near[:5]] if not rules else []}


def run(log=print) -> dict:
    eqs = pl.read_parquet(S.OUT)
    rep = {"items": _items(), "zones": _zones(), "boon": _boon(),
           "pos_rank_check_and_shift": {"pos_shift": S.pos_shift_report(eqs)},
           "cooldown_wait": _cooldown_rules()}
    print(json.dumps(rep, indent=1, ensure_ascii=False, default=str))
    return rep
