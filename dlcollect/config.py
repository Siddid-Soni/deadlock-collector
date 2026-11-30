"""Constants verified during Stage 0 discovery (see `collect.py discover`)."""

from __future__ import annotations

import datetime as dt

DATA_LAKE = "https://data.deadlock-api.com"
MANIFEST_URL = f"{DATA_LAKE}/v1/manifest.json"
API = "https://api.deadlock-api.com"
OPENAPI_URL = f"{API}/openapi.json"

# Patch windows (UTC).
DEFAULT_SINCE = "2026-11-30T15:23:00Z"  # latest hero balance update
WIDE_SINCE = "2026-11-26T17:22:00Z"  # start of the current major balance cycle

# Rank badges: badge = tier * 10 + subrank; tier 11 = Eternus (111..116).
ETERNUS_MIN_BADGE = 111
MIN_DURATION_S = 720
# A match that qualifies only via a leaderboard-verified pro must still be an Ascendant+ lobby.
PRO_LOBBY_MIN_BADGE = 101

# match_player columns pulled by Stage 1 (scalars ≈1% of each file's bytes; the two
# stats arrays add ≈2% more and are needed for per-player hero/objective damage).
STAGE1_COLUMNS = [
    "match_id", "start_time", "duration_s", "match_mode", "game_mode",
    "average_badge", "winning_team", "match_outcome", "not_scored", "low_pri_pool",
    "account_id", "player_slot", "team", "hero_id", "kills", "deaths", "assists",
    "net_worth", "last_hits", "denies", "player_level", "assigned_lane", "party",
    "abandon_match_time_s", "player_match_outcome", "player_rank_initial_display_rank",
    "won", "created_at",
]

STEAM64_BASE = 76561197960265728
VALVE_APP_ID = 1422450

PPS_COMPONENTS = ["souls_pm", "hero_dmg_pm", "obj_dmg_pm", "kill_participation", "deaths_pm"]


def parse_utc(s: str) -> dt.datetime:
    d = dt.datetime.fromisoformat(s.replace("Z", "+00:00"))
    return d if d.tzinfo else d.replace(tzinfo=dt.timezone.utc)
