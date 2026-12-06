"""Verified game constants read from patch_assets/<cv>/ and data/map_assets/ (nothing here is hand-typed).

* Boon curve: heroes.json `level_info` (identical for every selectable hero in cv 6897): level L needs
  `required_gold` net worth; Boon = level − 1 (0–35). Ability unlocks (`EAbilityUnlocks`) sit at levels 1/3/5/8 =
  0/500/1,400/3,200 souls, so the ultimate unlocks at 3,200 = Boon 7. Verified on 1,452 replay players: the 4th unlock
  is always the hero's `signature4` and never happens below 3,227 net worth (Stage 1 unlock time × state_1hz).
* Category investment: heroes.json `cost_bonuses` (identical for every hero): weapon 18→46%, vitality 20→38%,
  spirit 19→38% between the 3,200 and 4,800 thresholds — the 4.8k spike. Spend in a category = full shop cost of
  every item of that `item_slot_type` currently owned (a consumed component's cost is inside its upgrade's cost;
  a sold item leaves the total).
* Items: items.json `item_slot_type` (weapon/vitality/spirit), `item_tier`, `cost`, `is_active_item`,
  `component_items` (class names).
* Key abilities: every hero's `signature4` (ultimate) + signature abilities whose damage events coincide with a
  hard-CC onset on the victim far above the gun-hit baseline (pinned in key_abilities.json by `discover_key_abilities`).
* Map: data/map_assets/city_never_sleeps.json (see `zone_expr`).
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import polars as pl

from . import config as C
from . import io

SLOTS = ("weapon", "vitality", "spirit")
SPIKE = 4800
ULT_SOULS = 3200
KEY_ABILITIES_PATH = Path(__file__).with_name("key_abilities.json")
MAP_PATH = C.DATA / "map_assets" / "city_never_sleeps.json"


# ── boon curve ───────────────────────────────────────────────────────────────────────────────────────────────
@lru_cache(maxsize=None)
def boon_thresholds(cv: int | None = None) -> tuple[int, ...]:
    """required_gold for levels 1..36 (index 0 = Boon 0). Raises if heroes disagree (no silent guess)."""
    cv = cv or io.latest_cv()
    tabs = set()
    for h in io.heroes_json(cv).values():
        li = h.get("level_info") or {}
        if h.get("player_selectable") and not h.get("disabled") and li:
            tabs.add(tuple(int(li[k]["required_gold"]) for k in sorted(li, key=int)))
    if len(tabs) != 1:
        raise ValueError(f"heroes.json level_info is not universal in cv {cv} ({len(tabs)} tables)")
    return tabs.pop()


@lru_cache(maxsize=None)
def unlock_souls(cv: int | None = None) -> tuple[int, ...]:
    """Net worth of each ability unlock (levels whose bonus_currencies include EAbilityUnlocks)."""
    cv = cv or io.latest_cv()
    h = next(h for h in io.heroes_json(cv).values() if h.get("player_selectable") and h.get("level_info"))
    li = h["level_info"]
    return tuple(int(li[k]["required_gold"]) for k in sorted(li, key=int)
                 if "EAbilityUnlocks" in (li[k].get("bonus_currencies") or []))


def boon_expr(col: str, cv: int | None = None) -> pl.Expr:
    """net worth → Boon level 0..35 (count of thresholds ≤ nw, minus one)."""
    th = boon_thresholds(cv)
    return (pl.sum_horizontal([(pl.col(col).cast(pl.Int64) >= t).cast(pl.Int8) for t in th]) - 1).clip(0, 35) \
        .cast(pl.Int8)


def boon_of(nw: float, cv: int | None = None) -> int:
    return max(0, sum(nw >= t for t in boon_thresholds(cv)) - 1)


@lru_cache(maxsize=None)
def cost_bonuses(cv: int | None = None) -> dict[str, list[tuple[int, float]]]:
    cv = cv or io.latest_cv()
    tabs = {json.dumps(h["cost_bonuses"], sort_keys=True) for h in io.heroes_json(cv).values()
            if h.get("player_selectable") and not h.get("disabled") and h.get("cost_bonuses")}
    if len(tabs) != 1:
        raise ValueError(f"heroes.json cost_bonuses is not universal in cv {cv}")
    cb = json.loads(tabs.pop())
    return {s: [(int(x["gold_threshold"]), float(x["bonus"])) for x in cb[s]] for s in SLOTS}


def spike_jump(cv: int | None = None) -> dict[str, tuple[float, float]]:
    """Bonus % just below and at the 4,800 threshold per category (the non-linear jump)."""
    out = {}
    for s, rows in cost_bonuses(cv).items():
        below = max((b for t, b in rows if t < SPIKE), default=0.0)
        at = next(b for t, b in rows if t == SPIKE)
        out[s] = (below, at)
    return out


# ── items ────────────────────────────────────────────────────────────────────────────────────────────────────
@lru_cache(maxsize=None)
def item_meta() -> dict[int, dict]:
    """Every upgrade item across known patches: slot, tier, cost, is_active, component ids (latest cv wins)."""
    out: dict[int, dict] = {}
    for cv in io.asset_versions():
        raw = io.items_json(cv)
        cls = {v.get("class_name"): k for k, v in raw.items()}
        for k, v in io.upgrade_items(cv).items():
            out[k] = {"name": v.get("name") or v.get("class_name"), "slot": v.get("item_slot_type"),
                      "tier": int(v.get("item_tier") or 0), "cost": int(v.get("cost") or 0),
                      "is_active": bool(v.get("is_active_item")), "shopable": bool(v.get("shopable")),
                      "components": [cls[c] for c in (v.get("component_items") or []) if c in cls]}
    return out


@lru_cache(maxsize=None)
def ultimates(cv: int | None = None) -> dict[int, int]:
    """hero_id → ultimate ability_id (heroes.json items.signature4 resolved through items.json class_name)."""
    cv = cv or io.latest_cv()
    cls = {v.get("class_name"): k for k, v in io.items_json(cv).items()}
    return {int(h["id"]): cls[c] for h in io.heroes_json(cv).values()
            if (c := (h.get("items") or {}).get("signature4")) in cls}


@lru_cache(maxsize=None)
def signatures(cv: int | None = None) -> dict[int, dict[int, str]]:
    """hero_id → {ability_id: 'signature1'..'signature4'}."""
    cv = cv or io.latest_cv()
    cls = {v.get("class_name"): k for k, v in io.items_json(cv).items()}
    out = {}
    for h in io.heroes_json(cv).values():
        it = h.get("items") or {}
        out[int(h["id"])] = {cls[it[s]]: s for s in ("signature1", "signature2", "signature3", "signature4")
                             if it.get(s) in cls}
    return out


# ── key abilities (ultimate + empirically verified hard CC) ──────────────────────────────────────────────────
KEY_CC_MIN_RATE = 0.40       # CC-onset rate of the ability's casts (gun-hit baseline: median 0.07, p90 0.17)
KEY_CC_MIN_N = 30


def discover_key_abilities(write: bool = True, log=print) -> dict:
    """Per hero: ultimate + signature abilities whose casts (first hit on a victim after a ≥ 3 s gap) coincide with
    a hard-CC flag onset on that victim within ±1 s at ≥ KEY_CC_MIN_RATE (n ≥ KEY_CC_MIN_N). Casts are only visible
    when the ability deals damage, so delayed / damage-less CC (Warden Binding Word) cannot be detected."""
    st, cb = io.stage2("state_1hz"), io.stage2("combat_events")
    hero_of = st.select("match_id", "account_id", "hero_id").unique()
    cc = (st.select("match_id", "account_id", t=pl.col("t_sec").cast(pl.Int32),
                    cc=(pl.col("active_mod_flags") & C.HARD_CC_MASK) != 0).sort("match_id", "account_id", "t")
          .with_columns(onset=pl.col("cc") & ~pl.col("cc").shift(1).over("match_id", "account_id").fill_null(False)))
    on = cc.filter("onset").select("match_id", victim_id="account_id", t="t")
    d = (cb.filter(~pl.col("is_kill") & pl.col("ability_id").is_not_null() & pl.col("attacker_id").is_not_null())
         .join(hero_of.rename({"account_id": "attacker_id"}), on=["match_id", "attacker_id"]).sort("t_sec"))
    d = d.with_columns(new=pl.col("t_sec").diff().over("match_id", "attacker_id", "victim_id", "ability_id")
                       .fill_null(99) > 3)
    c = d.filter("new").select("match_id", "attacker_id", "victim_id", "hero_id", "ability_id",
                               t=pl.col("t_sec").floor().cast(pl.Int32))
    hit = pl.concat([c.join(on.with_columns(t=pl.col("t") - k), on=["match_id", "victim_id", "t"], how="semi")
                     for k in (-1, 0, 1)]).unique().with_columns(on=pl.lit(True))
    c = c.join(hit, on=c.columns, how="left").with_columns(pl.col("on").fill_null(False))
    rates = c.group_by("hero_id", "ability_id").agg(n=pl.len(), cc_rate=pl.col("on").mean())
    gun = {k for cv in io.asset_versions() for k, v in io.items_json(cv).items() if v.get("type") == "weapon"}
    g = rates.filter(pl.col("ability_id").is_in(list(gun)))
    base = {"gun_median": round(float(g["cc_rate"].median() or 0), 3),
            "gun_p90": round(float(g["cc_rate"].quantile(0.9) or 0), 3)}
    rmap = {(h, a): (n, r) for h, a, n, r in rates.iter_rows()}
    sig, ult = signatures(), ultimates()
    names = io.hero_names()
    out = {"_doc": "Key enemy cooldowns for cooldown-wait rules. ultimate = heroes.json signature4; cc = signature "
                   f"ability with hard-CC onset rate ≥ {KEY_CC_MIN_RATE} over ≥ {KEY_CC_MIN_N} casts in landed replays "
                   "(dlanalyze.gamedata.discover_key_abilities). Regenerate after a patch; hand edits are allowed.",
           "_baseline": base, "heroes": {}}
    for h, abil in sig.items():
        if h not in names:
            continue
        rows = []
        for a, slot in abil.items():
            n, r = rmap.get((h, a), (0, None))
            kind = "ultimate" if a == ult.get(h) else ("cc" if n >= KEY_CC_MIN_N and (r or 0) >= KEY_CC_MIN_RATE
                                                          else None)
            if kind:
                rows.append({"ability_id": a, "name": io.item_name(a), "slot": slot, "kind": kind, "casts_seen": n,
                             "cc_onset_rate": round(r, 3) if r is not None else None})
        if rows:
            out["heroes"][str(h)] = {"hero": names[h], "abilities": rows}
    if write:
        KEY_ABILITIES_PATH.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
        log(f"[gamedata] key abilities → {KEY_ABILITIES_PATH} ({sum(len(v['abilities']) for v in out['heroes'].values())}"
            f" abilities, baseline {base})")
    key_abilities.cache_clear()
    return out


@lru_cache(maxsize=1)
def key_abilities() -> dict[int, dict[int, dict]]:
    """hero_id → {ability_id: {name, kind, ...}} from key_abilities.json, else ultimates only."""
    if KEY_ABILITIES_PATH.exists():
        spec = json.loads(KEY_ABILITIES_PATH.read_text())
        return {int(h): {int(a["ability_id"]): a for a in v["abilities"]} for h, v in spec["heroes"].items()}
    return {h: {a: {"ability_id": a, "name": io.item_name(a), "kind": "ultimate"}} for h, a in ultimates().items()}


# ── map zones ────────────────────────────────────────────────────────────────────────────────────────────────
ZONES = ("open_map", "ally_walker", "enemy_walker", "rift_bridge", "midboss", "base_patron")
OBJECTIVE_ZONES = ("ally_walker", "enemy_walker", "rift_bridge", "midboss", "base_patron")


@lru_cache(maxsize=1)
def map_spec() -> dict:
    return json.loads(MAP_PATH.read_text())


def zone_expr(x: str, y: str, z: str, team: str, t: str) -> pl.Expr:
    """fight_zone for a point (columns x/y/z in Source 2 units), seen from the player on `team` at time `t`.
    Priority: base_patron > enemy_walker > ally_walker > midboss > rift_bridge (t ≥ rift first spawn) > open_map."""
    m = map_spec()
    d2 = lambda p: ((pl.col(x).cast(pl.Float64) - p[0]) ** 2 + (pl.col(y).cast(pl.Float64) - p[1]) ** 2).sqrt()
    team_c = pl.col(team).cast(pl.Int16)
    near = {0: pl.lit(False), 1: pl.lit(False)}
    for w in m["walkers"]:
        near[w["team"]] = near[w["team"]] | (d2(w["pos"]) <= w["radius"])
    base = {0: pl.lit(False), 1: pl.lit(False)}
    for p in m["patrons"]:
        base[p["team"]] = base[p["team"]] | (d2(p["pos"]) <= p["radius"]) | (d2(p["spawn"]) <= p["spawn_radius"])
    mb = m["midboss"]
    midboss = (d2(mb["pos"]) <= mb["radius"]) & (pl.col(z).cast(pl.Float64) <= mb["z_max"])
    rift = pl.lit(False)
    for b in m["rift_bridges"]:
        rift = rift | (d2(b["pos"]) <= b["radius"])
    rift = rift & (pl.col(t) >= m["timers"]["unstable_rift"]["first_spawn_s"][0])
    ally_walker = pl.when(team_c == 0).then(near[0]).otherwise(near[1])
    enemy_walker = pl.when(team_c == 0).then(near[1]).otherwise(near[0])
    in_base = base[0] | base[1]
    return (pl.when(in_base).then(pl.lit("base_patron"))
            .when(enemy_walker).then(pl.lit("enemy_walker"))
            .when(ally_walker).then(pl.lit("ally_walker"))
            .when(midboss).then(pl.lit("midboss"))
            .when(rift).then(pl.lit("rift_bridge"))
            .otherwise(pl.lit("open_map")))
