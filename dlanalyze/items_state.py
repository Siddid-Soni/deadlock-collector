"""Running shop state per player: category spend (W/V/S), active-item count and occupied slots at every acquisition.

Spend in a category = full shop cost (items.json) of every item of that `item_slot_type` the player owns right now.
An upgrade's cost already contains its component's cost, so the consumed component leaves the total when the upgrade
enters it (net category change = upgrade cost − component cost, no double counting); a sold item leaves the total.
Removals at the same timestamp are applied before acquisitions, and an `upgrade` also removes any of its owned
components even when the replay's `consumed` event is late or missing.

Sources:
* stage1 — Valve item history (`items` of stage1_match_players; owned on [game_time_s, sold_time_s)), every match.
  This is what attribution packets and the query pool use (their buy keys are Stage 1 times).
* stage2 — replay item_events (buy/upgrade vs sell/consumed/…_derived) with net worth at the event, used to validate
  the reconstruction (owned-item value vs net_worth) and for self-diffs.

Outputs (data/analysis/): item_spend.parquet (one row per acquisition) and spike_timing.parquet (per player: first
time each category reaches 4,800, primary category = first to cross, max simultaneous actives).
"""
from __future__ import annotations

import numpy as np
import polars as pl

from . import config as C
from . import gamedata as G
from . import io

OUT = C.ANALYSIS / "item_spend.parquet"
OUT_SPIKE = C.ANALYSIS / "spike_timing.parquet"
SLOT_IDX = {s: i for i, s in enumerate(G.SLOTS)}
REMOVE = ("sell", "consumed", "sell_derived", "consumed_derived")
ACQUIRE = ("buy", "upgrade")


def _replay(ev: pl.DataFrame) -> pl.DataFrame:
    """ev: match_id, account_id, hero_id, team, t, item_id, kind ('acq'|'rem'), [net_worth]. Sorted walk per player."""
    meta = G.item_meta()
    comp = {k: set(v["components"]) for k, v in meta.items()}
    slot = {k: SLOT_IDX.get(v["slot"], -1) for k, v in meta.items()}
    cost = {k: v["cost"] for k, v in meta.items()}
    act = {k: v["is_active"] for k, v in meta.items()}
    has_nw = "net_worth" in ev.columns
    ev = ev.with_columns(o=pl.when(pl.col("kind") == "rem").then(0).otherwise(1)).sort(
        "match_id", "account_id", "t", "o")
    cols = {c: ev[c].to_list() for c in ("match_id", "account_id", "hero_id", "team", "t", "item_id", "kind")}
    nws = ev["net_worth"].to_list() if has_nw else None
    rows = []
    key, owned, spend = None, set(), [0, 0, 0]
    for i in range(ev.height):
        k = (cols["match_id"][i], cols["account_id"][i])
        if k != key:
            key, owned, spend = k, set(), [0, 0, 0]
        it, kind = cols["item_id"][i], cols["kind"][i]
        if kind == "rem":
            if it in owned:
                owned.discard(it)
                if slot.get(it, -1) >= 0:
                    spend[slot[it]] -= cost[it]
            continue
        if it in owned:                                        # duplicate acquisition event
            continue
        before = list(spend)
        n_act_before = sum(act.get(x, False) for x in owned)
        for c in comp.get(it, ()):                             # upgrade consumes its owned components
            if c in owned:
                owned.discard(c)
                if slot.get(c, -1) >= 0:
                    spend[slot[c]] -= cost[c]
        owned.add(it)
        s = slot.get(it, -1)
        if s >= 0:
            spend[s] += cost.get(it, 0)
        r = {"match_id": k[0], "account_id": k[1], "hero_id": cols["hero_id"][i], "team": cols["team"][i],
             "t_sec": float(cols["t"][i]), "item_id": it, "slot": G.SLOTS[s] if s >= 0 else None,
             "tier": meta.get(it, {}).get("tier"), "cost": cost.get(it, 0),
             "net_cost": (spend[s] - before[s]) if s >= 0 else 0, "is_active": act.get(it, False),
             "weapon_before": before[0], "vitality_before": before[1], "spirit_before": before[2],
             "weapon_after": spend[0], "vitality_after": spend[1], "spirit_after": spend[2],
             "category_spend_before": before[s] if s >= 0 else None,
             "category_spend_after": spend[s] if s >= 0 else None,
             "crosses_4800_spike": bool(s >= 0 and before[s] < G.SPIKE <= spend[s]),
             "actives_before_buy": n_act_before, "actives_after_buy": sum(act.get(x, False) for x in owned),
             "occupied_slots": len(owned), "owned_value": sum(spend)}
        if nws is not None:
            r["net_worth"] = nws[i]
        rows.append(r)
    return pl.DataFrame(rows, infer_schema_length=None)


def stage1_events() -> pl.DataFrame:
    b = io.stage1_upgrade_buys()
    acq = b.select("match_id", "account_id", "hero_id", "team", t=pl.col("t_buy").cast(pl.Float64), item_id="item_id",
                   kind=pl.lit("acq"))
    rem = b.filter(pl.col("t_gone").is_not_null()).select(
        "match_id", "account_id", "hero_id", "team", t=pl.col("t_gone").cast(pl.Float64), item_id="item_id",
        kind=pl.lit("rem"))
    return pl.concat([acq, rem])


def stage2_events(ie: pl.DataFrame | None = None) -> pl.DataFrame:
    ie = io.stage2("item_events") if ie is None else ie
    if not ie.height:
        return pl.DataFrame()
    return ie.filter(pl.col("action").is_in(ACQUIRE + REMOVE)).select(
        "match_id", "account_id", "hero_id", "team", t=pl.col("t_sec").cast(pl.Float64), item_id="item_id",
        kind=pl.when(pl.col("action").is_in(ACQUIRE)).then(pl.lit("acq")).otherwise(pl.lit("rem")),
        net_worth="net_worth")


def spend_table(source: str, ev: pl.DataFrame) -> pl.DataFrame:
    if not ev.height:
        return pl.DataFrame()
    return _replay(ev).with_columns(source=pl.lit(source))


def spike_timing(sp: pl.DataFrame) -> pl.DataFrame:
    """Per (source, match, player): first t each category reaches 4,800 (null if never), primary category = the first
    to cross, max simultaneous actives and the max occupied slots."""
    first = (sp.filter(pl.col("crosses_4800_spike")).group_by("source", "match_id", "account_id", "slot")
             .agg(t=pl.col("t_sec").min()))
    piv = first.pivot(on="slot", index=["source", "match_id", "account_id"], values="t")
    for s in G.SLOTS:
        if s not in piv.columns:
            piv = piv.with_columns(pl.lit(None, pl.Float64).alias(s))
    piv = piv.rename({s: f"spike_{s}_s" for s in G.SLOTS})
    prim = first.sort("t").group_by("source", "match_id", "account_id").agg(
        primary_spike_cat=pl.col("slot").first(), primary_spike_s=pl.col("t").first())
    base = sp.group_by("source", "match_id", "account_id", "hero_id", "team").agg(
        max_actives=pl.col("actives_after_buy").max(), max_slots=pl.col("occupied_slots").max(),
        n_buys=pl.len())
    return base.join(piv, on=["source", "match_id", "account_id"], how="left").join(
        prim, on=["source", "match_id", "account_id"], how="left")


def validate(s2: pl.DataFrame) -> dict:
    """Owned-item value vs replay net worth at each acquisition (net worth also holds unspent souls, so the ratio is
    ≤ 1 by construction; how close it sits to 1 is the reconstruction check)."""
    if not s2.height:
        return {}
    v = s2.filter(pl.col("net_worth") > 0).with_columns(r=pl.col("owned_value") / pl.col("net_worth"))
    late = v.filter(pl.col("t_sec") >= 600)
    return {"stage2_buys": v.height, "owned_over_nw_median": round(float(v["r"].median()), 3),
            "owned_over_nw_p10_p90": [round(float(v["r"].quantile(.1)), 3), round(float(v["r"].quantile(.9)), 3)],
            "owned_over_nw_median_after_10m": round(float(late["r"].median()), 3) if late.height else None,
            "share_owned_gt_nw": round(float((v["r"] > 1.0).mean()), 4)}


def cross_check(s1: pl.DataFrame, s2: pl.DataFrame) -> dict:
    """Stage 1 vs Stage 2 reconstruction of the same players: category spend at 10:00."""
    def at(df, t):
        return (df.filter(pl.col("t_sec") <= t).sort("t_sec").group_by("match_id", "account_id")
                .agg(pl.col("weapon_after", "vitality_after", "spirit_after").last()))
    a = at(s1.filter(pl.col("match_id").is_in(s2["match_id"].unique().implode())), 600)
    b = at(s2, 600)
    j = a.join(b, on=["match_id", "account_id"], suffix="_s2")
    if not j.height:
        return {}
    diffs = np.concatenate([np.abs(j[f"{s}_after"].to_numpy() - j[f"{s}_after_s2"].to_numpy()) for s in G.SLOTS])
    return {"players": j.height, "abs_diff_10m_median": float(np.median(diffs)),
            "share_exact_10m": round(float((diffs == 0).mean()), 3)}


def run(log=print) -> dict:
    s1 = spend_table("stage1", stage1_events())
    s2 = spend_table("stage2", stage2_events())
    sp = pl.concat([x for x in (s1, s2) if x.height], how="diagonal_relaxed")
    io.write_parquet(sp, OUT)
    io.write_parquet(spike_timing(sp), OUT_SPIKE)
    rep = {"rows": sp.height,
           "crosses_4800_share_stage1": round(float(s1["crosses_4800_spike"].mean()), 4) if s1.height else None,
           "crosses_4800_share_stage2": round(float(s2["crosses_4800_spike"].mean()), 4) if s2.height else None,
           "max_actives_seen": int(sp["actives_after_buy"].max()), "max_slots_seen": int(sp["occupied_slots"].max())}
    rep |= {"nw_check": validate(s2), "s1_vs_s2": cross_check(s1, s2) if s2.height else {}}
    log(f"[items] {rep}")
    return rep


def load() -> pl.DataFrame | None:
    return pl.read_parquet(OUT) if OUT.exists() else None


def load_spikes() -> pl.DataFrame | None:
    return pl.read_parquet(OUT_SPIKE) if OUT_SPIKE.exists() else None
