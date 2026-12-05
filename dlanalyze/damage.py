"""Damage-type classification shared by telemetry and attribution packets.

boon `citadel_type` on hero→hero damage: 1 gun, 2 spirit, 3 melee are taken as-is. Any other type (observed: 7) is
resolved through the source `ability_id` in patch_assets/<cv>/items.json instead of being dropped:

* weapons (`type=="weapon"`, e.g. Venator's Ira Domini crossbow) and weapon-slot shop items (Siphon Bullets) → gun
* abilities (Venator's Consecrating Grenade, Lady Geist's Soul Exchange, Guided Owl, ...) and other shop items →
  spirit, which then flows through the spirit_burst / spirit_tick_dot classifiers by hit size and cadence
* explicit `DMG_OVERRIDES` (ability_id → class) win over the rule above

Observed on the first landed matches, type 7 is resist-ignoring damage (up to 30% of a Venator's damage).
If any attacker has > 1% of its damage in a type that is neither 1/2/3 nor resolvable — or in a type never seen
before (not in config.DMG_TYPES) — a warning is logged so nothing is silently dropped.
"""
from __future__ import annotations

from functools import lru_cache

import polars as pl

from . import config as C
from . import io

CLASS_CODE = {"gun": C.DMG_GUN, "spirit": C.DMG_SPIRIT, "melee": C.DMG_MELEE}
# Pinned decisions for the type-7 sources seen so far (also what the rule would pick; kept explicit for auditing).
DMG_OVERRIDES: dict[int, str] = {
    519002049: "gun",       # Venator — Ira Domini (citadel_weapon_priest_crossbow), ~250/hit
    911307831: "spirit",    # Venator — Consecrating Grenade (ability_priest_flashbang), 9/tick → DoT
    1307289689: "spirit",   # Lady Geist — Soul Exchange (ability_health_swap), large single hits → burst
    1282141666: "gun",      # Siphon Bullets (weapon-slot item), on-hit drain
    3242902780: "spirit",   # Grey Talon — Guided Owl
    1389230689: "spirit",   # Solomon — Develop Queen
}


@lru_cache(maxsize=1)
def ability_classes() -> dict[int, str]:
    out: dict[int, str] = {}
    for cv in io.asset_versions():
        for k, v in io.items_json(cv).items():
            t = v.get("type")
            if t == "weapon" or (t == "upgrade" and v.get("item_slot_type") == "weapon"):
                out[k] = "gun"
            elif t in ("ability", "upgrade"):
                out[k] = "spirit"
    out.update(DMG_OVERRIDES)
    return out


def classify(cb: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Adds `dmg_type_raw` and rewrites `dmg_type` to 1/2/3 where resolvable (unresolved → -1).

    Returns (classified_df, report) where report has one row per (match_id, attacker_id, dmg_type_raw) for
    non-1/2/3 damage with share of that attacker's damage and how it was resolved.
    """
    if cb.is_empty():
        return cb.with_columns(dmg_type_raw=pl.col("dmg_type")), pl.DataFrame()
    cls = {k: CLASS_CODE[v] for k, v in ability_classes().items()}
    core = pl.col("dmg_type").is_in([C.DMG_GUN, C.DMG_SPIRIT, C.DMG_MELEE])
    out = cb.with_columns(dmg_type_raw=pl.col("dmg_type")).with_columns(
        dmg_type=pl.when(core | pl.col("dmg_type").is_null()).then(pl.col("dmg_type"))
        .otherwise(pl.col("ability_id").replace_strict(cls, default=-1, return_dtype=pl.Int8)).cast(pl.Int8))
    dmg = out.filter(~pl.col("is_kill") & pl.col("attacker_id").is_not_null() & (pl.col("dmg") > 0))
    tot = dmg.group_by("match_id", "attacker_id").agg(total=pl.col("dmg").sum())
    rep = (dmg.filter(~pl.col("dmg_type_raw").is_in([C.DMG_GUN, C.DMG_SPIRIT, C.DMG_MELEE]))
           .group_by("match_id", "attacker_id", "dmg_type_raw")
           .agg(dmg=pl.col("dmg").sum(), unresolved=pl.col("dmg").filter(pl.col("dmg_type") == -1).sum(),
                to_gun=pl.col("dmg").filter(pl.col("dmg_type") == C.DMG_GUN).sum(),
                to_spirit=pl.col("dmg").filter(pl.col("dmg_type") == C.DMG_SPIRIT).sum(),
                abilities=pl.col("ability_id").unique())
           .join(tot, on=["match_id", "attacker_id"])
           .with_columns(share=pl.col("dmg") / pl.col("total"),
                         unresolved_share=pl.col("unresolved") / pl.col("total"),
                         known_type=pl.col("dmg_type_raw").is_in(list(C.DMG_TYPES))))
    return out, rep


def warn(rep: pl.DataFrame, log=print, hero_of: dict | None = None) -> int:
    """Log attackers with > 1% damage that is unresolved or of a never-seen dmg_type. Returns #warnings."""
    if rep.is_empty():
        return 0
    bad = rep.filter((pl.col("unresolved_share") > 0.01) | (~pl.col("known_type") & (pl.col("share") > 0.01)))
    for r in bad.iter_rows(named=True):
        h = (hero_of or {}).get((r["match_id"], r["attacker_id"]))
        log(f"[damage] WARNING match {r['match_id']} attacker {r['attacker_id']}"
            f"{' (' + io.hero_names().get(h, str(h)) + ')' if h is not None else ''}: dmg_type {r['dmg_type_raw']} = "
            f"{r['share']:.1%} of its damage ({r['unresolved_share']:.1%} unresolved; ability_ids {r['abilities']})"
            f"{'' if r['known_type'] else ' — NEW dmg_type, add it to config.DMG_TYPES / damage.DMG_OVERRIDES'}")
    return bad.height
