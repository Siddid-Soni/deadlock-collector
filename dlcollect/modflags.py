"""Combat-critical modifier categories -> bits of `active_mod_flags` (uint64).

Classification uses the *leaf* of boon's modifier path (`ability/.../leaf`), because a
modifier_id hashes the full path: e.g. `upgrade_healbane/modifier_healbane_debuff_proc` is
the item intrinsic on its owner, while `.../modifier_healbane_debuff` is the debuff on the victim.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import boon

# bit -> (category, include-regex on leaf, exclude-regex on leaf)
CATEGORIES: list[tuple[str, str, str | None]] = [
    ("unstoppable", r"(^|_)unstoppable($|_modifier)|^modifier_unstoppable$", None),
    ("invulnerable", r"invuln|^modifier_citadel_bubble$", r"boss|trooper"),  # Ethereal Shift = citadel_bubble
    ("disarm", r"^(disarm|modifier_citadel_disarmed)$", None),
    ("silence", r"silenced$|^silence(_modifier)?$|_silence$|silence_target$|silence_.*debuff$|silence_proc_debuff$",
     r"buildup|watcher|aura$|tech_damage_reduction|contraptions$|proc_active"),
    ("stun", r"stun(ned)?(_no_cc_diminish)?$|parried_stun|salvage_stun|catapult_damage_stun", r"delayed"),
    ("sleep", r"asleep$|sleeping$|^modifier_(citadel_)?sleep$", None),
    ("immobilize", r"root$|immobiliz|petrif(y)?$|_petrify$|^freeze(_debuff)?$|_freeze$|^tethered$|lockdown_debuff",
     r"bola_slow|aura"),
    ("anti_heal", r"healbane_debuff$|heal_reduction|anti_?heal|toxic_bullets_debuff|decay_debuff|bleeding_bullets_damageovertime$|spirit_burn_dot$", r"proc$"),
    ("barrier", r"barrier|spellshield_buff|galvanic_tech_shield|regenerating_bullet_shield|mind_shield",
     r"tracker|doorway|^deathbarrier$|breakable"),
    ("metal_skin", r"metal_skin", r"intrinsic"),
    ("knockdown", r"^modifier_citadel_knockdown$", None),
    ("slow", r"(^|_)slow($|_base$|_modifier$)|_slow_", r"firerate|climb_rope"),
    ("curse_hex", r"curse|hex", r"cheater|non_hero|area_modifier$"),
]
# extra full-path includes where the leaf alone is too generic (e.g. ".../debuff")
PATH_INCLUDE = {"anti_heal": re.compile(r"^upgrade_inhibitor/.*/debuff$")}
GLOBAL_EXCLUDE = re.compile(r"intrinsic|watcher|immunity|_immune$|^modifier_base$|intrinsic_stats", re.I)


def build_flag_map(data_version: str | None) -> tuple[dict[int, int], dict]:
    """Return ({modifier_id: bitvalue}, json-able legend) for a boon-data catalog version."""
    try:
        names = boon.modifier_names(data_version)
        used = data_version
    except Exception:
        names = boon.modifier_names()
        used = None
    mapping: dict[int, int] = {}
    legend: dict = {"boon_data_version": used, "bits": {}}
    for bit, (cat, inc, exc) in enumerate(CATEGORIES):
        inc_re, exc_re = re.compile(inc, re.I), re.compile(exc, re.I) if exc else None
        members = []
        for mid, path in names.items():
            leaf = path.rsplit("/", 1)[-1]
            by_path = cat in PATH_INCLUDE and PATH_INCLUDE[cat].search(path)
            if not by_path and (GLOBAL_EXCLUDE.search(leaf) or not inc_re.search(leaf) or (exc_re and exc_re.search(leaf))):
                continue
            mapping[mid] = mapping.get(mid, 0) | (1 << bit)
            members.append({"modifier_id": mid, "name": path})
        legend["bits"][str(bit)] = {"category": cat, "mask": 1 << bit, "modifiers": sorted(members, key=lambda m: m["name"])}
    return mapping, legend


def save_legend(legend: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(legend, indent=1))
    tmp.replace(path)
