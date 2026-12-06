"""Item taxonomy and hero baseline threats, built by Claude Code harness agents (no API calls).

Flow (``analyze.py taxonomy``):
  1. ``export``: write grounded fact sheets (from patch_assets/<cv>/items.json + heroes.json only) as job batches
     under data/analysis/jobs/taxonomy/<cv>/{items,heroes}_NN.json, each naming the result file the agent must write.
  2. Harness subagents (Claude Code ``Agent`` tool) read a batch and write ``results/<batch>.json``.
  3. ``ingest``: validate every agent record against the vocab + ground truth. Factual fields (slot, tier, cost) always
     come from items.json; invalid or missing records fall back to the deterministic heuristic, tagged
     ``source="heuristic"``.
Outputs: data/analysis/item_taxonomy.json, data/analysis/hero_baseline_threats.json (keyed by client_version).
"""
from __future__ import annotations

import html
import json
import math
import re
import sys
from pathlib import Path

from . import config as C
from . import io

TAG_RE = re.compile(r"<svg.*?</svg>|<[^>]+>", re.S)
WS_RE = re.compile(r"\s+")


def clean(s) -> str:
    if not s:
        return ""
    s = s.replace("<br>", " ").replace("<br/>", " ")
    return WS_RE.sub(" ", html.unescape(TAG_RE.sub("", str(s)))).strip()


def _props(item: dict, limit: int = 14) -> list[str]:
    out = []
    for k, p in (item.get("properties") or {}).items():
        if not isinstance(p, dict):
            continue
        v, label = p.get("value"), p.get("label")
        if not label or v in (None, "", "0", "0.0", 0, "-1", "-1.0", -1):
            continue
        post = p.get("postfix") or ""
        out.append(f"{label}: {v}{'' if str(v).endswith(post) else post}")
    return out[:limit]


def _text(item: dict) -> str:
    parts = []
    for sec in item.get("tooltip_sections") or []:
        for a in sec.get("section_attributes") or []:
            t = clean(a.get("loc_string"))
            if t:
                parts.append(f"[{sec.get('section_type')}] {t}")
    d = item.get("description")
    if isinstance(d, dict):
        parts += [clean(v) for v in d.values() if isinstance(v, str) and clean(v)]
    elif isinstance(d, str):
        parts.append(clean(d))
    seen, out = set(), []
    for p in parts:
        if p not in seen:
            seen.add(p)
            out.append(p)
    return " ".join(out)[:900]


def item_sheet(item: dict, cv: int) -> dict:
    comps = [io.item_name(_cid(c, cv), cv) if _cid(c, cv) else c for c in item.get("component_items") or []]
    return {
        "item_id": int(item["id"]), "name": item.get("name"), "class_name": item.get("class_name"),
        "slot_type": item.get("item_slot_type"), "tier": int(item.get("item_tier") or 0),
        "cost": int(item.get("cost") or 0), "activation": item.get("activation"),
        "is_active_item": bool(item.get("is_active_item")), "components": comps,
        "stats": _props(item), "text": _text(item),
    }


def _cid(class_name: str, cv: int) -> int | None:
    for k, v in io.items_json(cv).items():
        if v.get("class_name") == class_name:
            return k
    return None


def shop_items(cv: int) -> dict[int, dict]:
    return {k: v for k, v in io.upgrade_items(cv).items() if v.get("shopable") and not v.get("disabled")}


# ── deterministic heuristic (fallback + sanity reference) ────────────────────────────────────────────────────
_RULES: list[tuple[str, str]] = [
    ("gun_sustained", r"bullet (resist|armor|shield)|bullet damage returned|bullet evasion|return fire|bulletarmor"),
    ("melee_pressure", r"melee (resist|damage reduction)|parry|rebuttal|heavy melee.*resist"),
    ("spirit_burst", r"spirit (resist|armor|shield)|spirit damage returned|barrier|absorb|spirit evasion|techarmor"),
    ("spirit_tick_dot", r"spirit resist|debuff (duration|removal)|purge|cleanse|techarmor"),
    ("hard_cc_lockdown", r"unstoppable|debuff (remov|reduc)|status resist|immune to (stun|silence)|dispel|cleanse"),
    ("mobility_airborne", r"slow|root|knockdown|airborne|gravity|immobiliz|tether|move speed reduction|petrif"),
    ("sustain_heal", r"heal(ing)? reduction|anti-?heal|healbane|healamp.*penalty|reduces? (healing|regen)"),
    ("anti_tank_resist_shred", r"(bullet|spirit) resist(ance)? reduction|reduces? (bullet|spirit) resist|shred|"
                               r"armor (reduction|shred)|% max health|current health|bonus health damage"),
]
_TIMING = r"unstoppable|debuff remov|reflect|parry|ethereal|metal skin|rescue|knockdown|curse|silence|warp|" \
          r"return fire|majestic leap|blink|dispel|stun|counterspell|diviner"


def heuristic_item(sheet: dict) -> dict:
    blob = (" ".join(sheet["stats"]) + " " + sheet["text"] + " " + (sheet["class_name"] or "")).lower()
    blob += " " + " ".join(k.lower() for k in sheet.get("_prop_keys", []))
    buckets = [b for b, pat in _RULES if re.search(pat, blob)]
    if not buckets:
        buckets = ["core_scaling_non_counter"]
    reactive = any(b != "core_scaling_non_counter" for b in buckets)
    if not sheet["is_active_item"] or sheet["activation"] in (None, "passive"):
        tax = "passive"
    elif re.search(_TIMING, blob):
        tax = "timing_critical_active"
    else:
        tax = "simple_active"
    first = sheet["text"].split(". ")[0][:220] if sheet["text"] else ""
    return {"counter_buckets": buckets, "is_reactive_counter": reactive, "execution_tax": tax,
            "mechanics_summary": first or ", ".join(sheet["stats"][:4]), "source": "heuristic"}


# ── heroes ───────────────────────────────────────────────────────────────────────────────────────────────────
def hero_sheet(hero: dict, cv: int) -> dict:
    by_class = {v.get("class_name"): v for v in io.items_json(cv).values()}
    hi = hero.get("items") or {}
    abilities = []
    for slot in ("signature1", "signature2", "signature3", "signature4"):
        a = by_class.get(hi.get(slot))
        if a:
            abilities.append({"slot": slot, "name": a.get("name"), "stats": _props(a, 10), "text": _text(a)[:420]})
    weapon = by_class.get(hi.get("weapon_primary")) or {}
    wi = weapon.get("weapon_info") or {}
    winfo = {k: wi.get(k) for k in ("bullet_damage", "rounds_per_sec", "clip_size", "bullets", "damage_falloff_start_range",
                                    "damage_falloff_end_range") if wi.get(k) is not None}
    ss = hero.get("starting_stats") or {}
    stats = {k: (ss.get(k) or {}).get("value") for k in ("max_health", "base_health_regen", "max_move_speed",
                                                         "light_melee_damage", "heavy_melee_damage")}
    return {"hero_id": int(hero["id"]), "name": hero.get("name"), "hero_type": hero.get("hero_type"),
            "tags": hero.get("tags"), "gun_tag": hero.get("gun_tag"), "weapon": winfo, "starting_stats": stats,
            "abilities": abilities}


def heuristic_hero(sheet: dict) -> dict:
    txt = " ".join((a["text"] + " " + " ".join(a["stats"])) for a in sheet["abilities"]).lower()
    f = lambda pat, base, step=0.2, cap=1.0: min(cap, base + step * len(re.findall(pat, txt)))
    vec = {
        "gun_sustained": 0.7 if sheet.get("hero_type") in ("marksman", "assassin") else 0.5,
        "melee_pressure": f(r"melee|charge|punch|slam", 0.15, 0.15, 0.8),
        "spirit_burst": f(r"(damage: (1[5-9]\d|[2-9]\d\d))|burst|explod|detonat", 0.2, 0.15),
        "spirit_tick_dot": f(r"per second|dps|burn|over time|bleed|poison", 0.1, 0.2),
        "hard_cc_lockdown": f(r"stun|root|silence|sleep|immobil|disarm|knock|petrif|hex|tether", 0.05, 0.2),
        "mobility_airborne": f(r"dash|fly|flight|leap|jump|airborne|teleport|glide|launch", 0.2, 0.15),
        "sustain_heal": f(r"heal|lifesteal|regen|barrier|shield", 0.1, 0.15),
    }
    return {"threat": {k: round(v, 2) for k, v in vec.items()}, "rationale": "keyword heuristic over ability text",
            "source": "heuristic"}


# ── job export / ingest ──────────────────────────────────────────────────────────────────────────────────────
ITEM_INSTRUCTIONS = (
    "You classify Deadlock shop items for a counter-build analysis. Use ONLY the facts in each item's sheet (stats + "
    "text); do not use outside knowledge or guess numbers. For each item output an object with: item_id (int, copied), "
    "counter_buckets (non-empty list, subset of COUNTER_BUCKETS; a bucket X means the item specifically answers an "
    "ENEMY threat of type X, e.g. bullet resist -> gun_sustained, anti-heal -> sustain_heal, debuff removal/"
    "unstoppable -> hard_cc_lockdown, slows/roots/knockdown -> mobility_airborne, resist shred/%-health damage -> "
    "anti_tank_resist_shred; items that only add own power use [\"core_scaling_non_counter\"]), "
    "is_reactive_counter (true iff the main reason to buy it is to answer a specific enemy threat), execution_tax "
    "(passive = no button; simple_active = press any time for value; timing_critical_active = must be pressed in "
    "reaction to a specific enemy action/window to work), mechanics_summary (<= 220 chars, factual, from the sheet). "
    "Write ONLY a JSON array of these objects (one per item, same order) to RESULT_PATH. No prose in the file.")

HERO_INSTRUCTIONS = (
    "You profile Deadlock heroes as THREATS an enemy must counter. Use ONLY each hero's sheet (weapon numbers, "
    "starting stats, ability text/stats). For each hero output: hero_id (int, copied), threat (object with exactly the "
    "7 keys of THREAT_AXES, each a float 0..1 = how much this hero's kit pressures an enemy along that axis at "
    "typical high-rank play: gun_sustained = sustained weapon DPS; melee_pressure = melee-centric damage/engage; "
    "spirit_burst = big ability damage in < 3.5 s; spirit_tick_dot = damage over time; hard_cc_lockdown = stun/"
    "root/silence/sleep/disarm/knockdown; mobility_airborne = dashes/flight/airborne/teleports; sustain_heal = "
    "self/ally healing, lifesteal, shields), rationale (<= 160 chars, cite the abilities). "
    "Write ONLY a JSON array of these objects (one per hero, same order) to RESULT_PATH. No prose in the file.")


def job_dir(cv: int) -> Path:
    return C.JOBS / "taxonomy" / str(cv)


def export_jobs(cv: int, batch: int = 30) -> list[Path]:
    d = job_dir(cv)
    (d / "results").mkdir(parents=True, exist_ok=True)
    items = [item_sheet(v, cv) for v in shop_items(cv).values()]
    items.sort(key=lambda s: (s["slot_type"] or "", s["tier"], s["name"] or ""))
    seen = set(io.stage1_players()["hero_id"].unique().to_list())
    heroes = [hero_sheet(h, cv) for k, h in io.heroes_json(cv).items() if k in seen]
    paths = []
    for kind, rows, instr, vocab in (("items", items, ITEM_INSTRUCTIONS, {"COUNTER_BUCKETS": C.COUNTER_BUCKETS,
                                                                          "EXECUTION_TAX": C.EXECUTION_TAX}),
                                     ("heroes", heroes, HERO_INSTRUCTIONS, {"THREAT_AXES": C.THREAT_AXES})):
        n = math.ceil(len(rows) / batch)
        for i in range(n):
            p = d / f"{kind}_{i:02d}.json"
            res = d / "results" / p.name
            io.write_json({"kind": kind, "client_version": cv, "instructions": instr.replace("RESULT_PATH", str(res)),
                           "result_path": str(res.resolve()), **vocab, kind: rows[i * batch:(i + 1) * batch]}, p)
            paths.append(p)
    return paths


def _load_results(cv: int, kind: str) -> dict[int, dict]:
    out: dict[int, dict] = {}
    for p in sorted((job_dir(cv) / "results").glob(f"{kind}_*.json")):
        try:
            data = json.loads(p.read_text())
        except json.JSONDecodeError:
            continue
        for r in data if isinstance(data, list) else []:
            key = r.get("item_id" if kind == "items" else "hero_id")
            if isinstance(key, (int, str)) and str(key).isdigit():
                out[int(key)] = r
    return out


def _valid_item(r: dict) -> str | None:
    b = r.get("counter_buckets")
    if not isinstance(b, list) or not b or any(x not in C.COUNTER_BUCKETS for x in b):
        return "counter_buckets"
    if not isinstance(r.get("is_reactive_counter"), bool):
        return "is_reactive_counter"
    if r.get("execution_tax") not in C.EXECUTION_TAX:
        return "execution_tax"
    if not isinstance(r.get("mechanics_summary"), str) or not r["mechanics_summary"].strip():
        return "mechanics_summary"
    return None


def _valid_hero(r: dict) -> str | None:
    t = r.get("threat")
    if not isinstance(t, dict) or set(t) != set(C.THREAT_AXES):
        return "threat keys"
    if any(not isinstance(v, (int, float)) or not 0 <= v <= 1 for v in t.values()):
        return "threat range"
    return None


def build(cv: int, empirical: dict[int, dict] | None = None) -> tuple[dict, dict, dict]:
    """Merge agent results (validated) with heuristic fallback. Returns (items, heroes, report)."""
    agent_items, agent_heroes = _load_results(cv, "items"), _load_results(cv, "heroes")
    items, rep = {}, {"items_agent": 0, "items_heuristic": 0, "items_rejected": {}, "heroes_agent": 0,
                      "heroes_heuristic": 0, "heroes_rejected": {}}
    for k, v in shop_items(cv).items():
        sheet = item_sheet(v, cv)
        sheet["_prop_keys"] = list((v.get("properties") or {}).keys())
        rec = {"name": sheet["name"], "class_name": sheet["class_name"], "slot_type": sheet["slot_type"],
               "tier": sheet["tier"], "cost": sheet["cost"]}
        a = agent_items.get(k)
        err = _valid_item(a) if a else "missing"
        if err is None:
            rec |= {f: a[f] for f in ("counter_buckets", "is_reactive_counter", "execution_tax")}
            rec["mechanics_summary"] = a["mechanics_summary"].strip()[:300]
            rec["source"] = "agent"
            rep["items_agent"] += 1
        else:
            rec |= heuristic_item(sheet)
            rep["items_heuristic"] += 1
            if a:
                rep["items_rejected"][k] = err
        items[str(k)] = rec
    rep["overrides"] = apply_overrides(items, cv)
    heroes = {}
    seen = set(io.stage1_players()["hero_id"].unique().to_list())
    for k, h in io.heroes_json(cv).items():
        if k not in seen:
            continue
        a = agent_heroes.get(k)
        err = _valid_hero(a) if a else "missing"
        if err is None:
            prior = {"threat": {ax: float(a["threat"][ax]) for ax in C.THREAT_AXES},
                     "rationale": str(a.get("rationale", ""))[:200], "source": "agent"}
            rep["heroes_agent"] += 1
        else:
            prior = heuristic_hero(hero_sheet(h, cv))
            rep["heroes_heuristic"] += 1
            if a:
                rep["heroes_rejected"][k] = err
        rec = {"name": h.get("name"), "prior": prior["threat"], "prior_source": prior["source"],
               "rationale": prior["rationale"], "threat": dict(prior["threat"]), "n_telemetry": 0}
        emp = (empirical or {}).get(k)
        if emp and emp.get("n", 0) > 0:      # shrink the prior toward observed telemetry: w = n / (n + 5)
            w = emp["n"] / (emp["n"] + 5)
            rec["threat"] = {ax: round((1 - w) * rec["prior"][ax] + w * emp["vec"][ax], 3) for ax in C.THREAT_AXES}
            rec["n_telemetry"] = emp["n"]
        heroes[str(k)] = rec
    return items, heroes, rep


def run(cv: int, empirical: dict[int, dict] | None = None) -> dict:
    items, heroes, rep = build(cv, empirical)
    for name, payload in (("item_taxonomy.json", items), ("hero_baseline_threats.json", heroes)):
        path = C.ANALYSIS / name
        allv = json.loads(path.read_text()) if path.exists() else {}
        allv[str(cv)] = payload
        allv["_latest"] = max(int(x) for x in allv if x.isdigit())
        io.write_json(allv, path)
    return rep


OVERRIDES_PATH = Path(__file__).with_name("taxonomy_overrides.json")
OVERRIDABLE = {"counter_buckets", "is_reactive_counter", "execution_tax", "mechanics_summary", "team_redundancy"}
TEAM_REDUNDANCY = (None, "diminishing", "shared_utility")
_logged: set[int] = set()
_warned: set[tuple] = set()


def apply_overrides(items: dict, cv: int, log=None) -> list[str]:
    """Merge taxonomy_overrides.json into `items` (keyed by str(item_id)) in place. Returns applied descriptions."""
    if not OVERRIDES_PATH.exists():
        return []
    spec = json.loads(OVERRIDES_PATH.read_text())
    rules = dict(spec.get("all", {}))
    rules.update(spec.get("by_cv", {}).get(str(cv), {}))
    index = {}
    for k, rec in items.items():
        for key in (k, rec.get("name"), rec.get("class_name")):
            if key:
                index[str(key).lower()] = k
    raw = {}                                                   # every items.json entry, shop or not
    try:
        for iid, rec in io.items_json(cv).items():
            for key in (iid, rec.get("name"), rec.get("class_name")):
                if key:
                    raw[str(key).lower()] = rec
    except FileNotFoundError:
        pass
    applied, warn = [], []
    for key, patch in rules.items():
        k = index.get(str(key).lower())
        if k is None:
            hit = raw.get(str(key).lower())
            why = (f"matches items.json {hit.get('name')!r} ({hit.get('class_name')}, type {hit.get('type')}) but it "
                   f"is not a shop upgrade in the taxonomy" if hit else
                   f"matches no item name/class_name/id in patch_assets/{cv}/items.json")
            warn.append(f"WARNING taxonomy override key {key!r} {why} (override skipped)")
            continue
        changes = []
        for f, v in patch.items():
            if f.startswith("_"):
                continue
            if f not in OVERRIDABLE:
                raise ValueError(f"taxonomy override {key}.{f}: field not overridable")
            if f == "counter_buckets" and (not v or any(b not in C.COUNTER_BUCKETS for b in v)):
                raise ValueError(f"taxonomy override {key}: bad counter_buckets {v}")
            if f == "execution_tax" and v not in C.EXECUTION_TAX:
                raise ValueError(f"taxonomy override {key}: bad execution_tax {v}")
            if f == "team_redundancy" and v not in TEAM_REDUNDANCY:
                raise ValueError(f"taxonomy override {key}: bad team_redundancy {v}")
            if items[k].get(f) != v:
                changes.append(f"{f} {items[k].get(f)!r}→{v!r}")
            items[k][f] = v
        items[k]["override"] = True
        applied.append(f"{items[k]['name']}: " + ("; ".join(changes) if changes else "pinned (already matches)"))
    for w in warn:                                             # always surfaced, never silently skipped
        if (cv, w) not in _warned:
            _warned.add((cv, w))
            print(f"[taxonomy] cv {cv} · {w}", file=sys.stderr)
    if log and cv not in _logged:
        _logged.add(cv)
        for a in applied:
            log(f"[taxonomy] override cv {cv} · {a}")
    return applied + warn


def load(name: str, cv: int | None = None) -> dict:
    path = C.ANALYSIS / name
    if not path.exists():
        return {}
    allv = json.loads(path.read_text())
    key = str(cv) if cv and str(cv) in allv else str(allv.get("_latest"))
    return allv.get(key, {})


def taxonomy(cv: int | None = None, log=None) -> dict[int, dict]:
    """Item taxonomy with taxonomy_overrides.json merged on top (logged once per process to stderr)."""
    items = load("item_taxonomy.json", cv)
    if items:
        path = C.ANALYSIS / "item_taxonomy.json"
        use_cv = cv or json.loads(path.read_text()).get("_latest")
        apply_overrides(items, int(use_cv), log or (lambda m: print(m, file=sys.stderr)))
    return {int(k): v for k, v in items.items()}


def hero_threats(cv: int | None = None) -> dict[int, dict]:
    return {int(k): v for k, v in load("hero_baseline_threats.json", cv).items()}
