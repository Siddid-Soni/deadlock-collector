"""Stage 0: verify live schemas/endpoints/versions instead of trusting hardcoded guesses."""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import boon

from .assets import fetch_version_map
from .config import API, MANIFEST_URL, OPENAPI_URL, parse_utc
from .http import PoliteClient
from .stage2 import BOON_VERSION

TABLES = ["match_player", "leaderboard", "match_salts", "steam_profile_observed_names"]
ENDPOINTS = [
    "/v1/assets/client-versions", "/v1/assets/items", "/v1/assets/heroes", "/v1/assets/modifiers",
    "/v1/matches/{match_id}/salts", "/v1/assets/steam-info/all",
]
REQUIRED_MATCH_PLAYER = {
    "match_id", "start_time", "duration_s", "match_mode", "game_mode", "average_badge", "account_id",
    "hero_id", "team", "abandon_match_time_s", "created_at", "player_rank_initial_display_rank",
    "stats.player_damage", "stats.boss_damage",
}


def run_discover(out_dir: Path, since: str, sample_dem: str | None, log=print) -> dict:
    api = PoliteClient(min_interval=0.05)
    report: dict = {"generated_at": dt.datetime.now(dt.timezone.utc).isoformat(), "boon_version": BOON_VERSION}

    man = api.get_json(MANIFEST_URL)
    report["manifest"] = {"version": man["version"], "generated_at": man["generated_at"], "tables": {}, "views": {}}
    for t in TABLES:
        tb = man["tables"][t]
        kinds: dict[str, int] = {}
        for f in tb["files"]:
            kinds[f["kind"]] = kinds.get(f["kind"], 0) + 1
        report["manifest"]["tables"][t] = {
            "columns": [(c["name"], c["type"]) for c in tb["columns"]],
            "files": len(tb["files"]), "file_kinds": kinds, "bytes": sum(f["bytes"] for f in tb["files"]),
            "partition_expr": tb.get("partition_expr"), "example_url": f"{man['public_url']}/{tb['files'][0]['key']}",
        }
        log(f"[discover] {t}: {len(tb['columns'])} cols, {len(tb['files'])} files {kinds}, "
            f"{report['manifest']['tables'][t]['bytes'] / 1e9:.2f} GB")
    for v in ("match_player_latest",):
        if v in man.get("views", {}):
            report["manifest"]["views"][v] = man["views"][v]["sql"]
            log(f"[discover] view {v}: {man['views'][v]['sql']}")
    lb_cols = {c for c, _ in report["manifest"]["tables"]["leaderboard"]["columns"]}
    missing = REQUIRED_MATCH_PLAYER - {c for c, _ in report["manifest"]["tables"]["match_player"]["columns"]}
    report["checks"] = {"match_player_missing_required": sorted(missing), "leaderboard_has_account_id": "account_id" in lb_cols}
    log(f"[discover] leaderboard columns: {sorted(lb_cols)} (has account_id: {'account_id' in lb_cols})")
    if missing:
        log(f"[discover] WARNING match_player missing required columns: {sorted(missing)}")

    oa = api.get_json(OPENAPI_URL)
    report["openapi"] = {}
    for ep in ENDPOINTS:
        spec = oa["paths"].get(ep, {}).get("get")
        params = [(p["name"], p["in"], p.get("required", False)) for p in (spec or {}).get("parameters", [])]
        report["openapi"][ep] = {"present": spec is not None, "params": params}
        log(f"[discover] GET {ep}: {'OK' if spec else 'MISSING'} params={params}")

    vmap, infos, versions = fetch_version_map(api)
    win = vmap.window(parse_utc(since))
    report["client_versions"] = {"latest_listed": versions[-1], "latest_by_date": vmap.latest, "window": win}
    log(f"[discover] latest client_version: {versions[-1]}; versions live since {since}: {win}")

    report["boon"] = {"available_datasets": boon.Demo.available_datasets()}
    log(f"[discover] boon {BOON_VERSION} datasets: {report['boon']['available_datasets']}")
    if sample_dem:
        d = boon.Demo(sample_dem, preload=False)
        d.load("kills", "damage", "item_purchases", "active_modifiers")
        cols = {
            "players": d.players.columns, "kills": d.kills.columns, "damage": d.damage.columns,
            "item_purchases": d.item_purchases.columns, "active_modifiers": d.active_modifiers.columns,
            "player_ticks(snapshot)": d.snapshots("player_ticks", ticks=[d.game_start_tick or 0]).columns,
            "enemy_minimap_ticks": d.enemy_minimap_ticks(ticks=[d.game_start_tick or 0]).columns,
        }
        report["boon"]["sample"] = {"path": sample_dem, "build": d.build, "match_id": d.match_id,
                                    "tick_rate": d.tick_rate, "columns": cols}
        for k, v in cols.items():
            log(f"[discover] boon {k}: {v}")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "schema_discovery.json").write_text(json.dumps(report, indent=1, default=str))
    log(f"[discover] wrote {out_dir / 'schema_discovery.json'}")
    api.close()
    return report


__all__ = ["run_discover", "API"]
