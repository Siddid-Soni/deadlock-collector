# deadlock-collector

Two-stage, zero-raw-storage collector of slim Eternus telemetry for the current Deadlock patch:
counter-item timing, playstyle shifts, and engage-vs-avoid decisions.

```bash
uv sync
uv run collect.py discover [--sample-dem X.dem]      # Stage 0: verify live schemas/endpoints/versions
uv run collect.py --dry-run                          # Stage 1 + one real replay, prints checks
uv run collect.py --max-demos 100 --workers 3        # full run; idempotent and resumable
uv run collect.py --hero Haze --wide-patch           # hero focus, widened window
```

Flags: `--since` (default `2026-11-30T15:23:00Z`), `--wide-patch` (→ `2026-11-26T17:22:00Z`), `--hero` (id or
name), `--max-demos` (100), `--workers` (3), `--out-dir` (`./data`), `--dry-run`, plus `--rank-filter
{either,lobby,leaderboard}`, `--skip-stage1`, `--retry-failed`, `--flush-every`, `--replay-interval`.

## Stage 0 findings these choices rest on (re-check with `collect.py discover`)

| Finding | Consequence |
|---|---|
| `match_player` is 896 GB in 2,321 files (base: start_time/match_id stats; residual/delta: created_at `lo/hi` only, one row group each) | File pruning uses the manifest stats; only ~20 projected columns are range-read (≈3% of selected bytes) |
| `match_player_latest` view dedups on `(match_id, account_id, start_time)` | We dedup on `(match_id, account_id)` by newest `created_at`, as specified |
| `leaderboard` has **no `account_id`**, only `account_name` (latest snapshot ≈ top 1000/region) | Names are linked through `steam_profile_observed_names`, keeping only names that map to exactly one account, and only trusted when that account entered the match at Eternus badge (≥111). Matches that qualify only through such a pro must be Ascendant+ lobbies |
| Eternus = badge tier 11 (`badge // 10 == 11`, 111–116) | Lobby filter: `average_badge ≥ 111` |
| Many matches have `metadata_salt` but `replay_salt = NULL` | Only salted matches enter Stage 2; `/v1/matches/{id}/salts?disable_steam=true` fills IDs missing from the `match_salts` snapshot (the Steam path is capped at 3 req/h, so it is never used) |
| Valve serves **Zstandard** bytes at the `…dem.bz2` URL | The decompressor detects the format from the magic bytes (zstd / bzip2 / raw `PBDEMS2`) |
| Demo `build` (e.g. 10932) ≠ asset `client_version` (e.g. 6897) | `client_version` = the version live at `start_time`, taken from `/v1/assets/steam-info/all` |
| Demo `team_num` 2/3 ↔ Data Lake `Team0`/`Team1` | `team` is 0/1 everywhere, cross-checked against Stage 1 per account |
| boon `player_ticks` omits pawns it can't resolve (mostly dead players) | `state_1hz` is a full 12×T grid; those rows have `alive=false` and null position/HP |

## Stage 1 → `data/stage1_*.parquet`

* Filters: `match_mode='Ranked'`, `game_mode='Normal'`, `duration_s ≥ 720`, 12 players (6v6), no abandons
  (`abandon_match_time_s>0`), no `Penalized/PenalizedParty/NotScored` players, `match_outcome='TeamWin'`, not
  `not_scored`. **Wins and losses are both kept.**
* **PPS**: per player, z-score within `hero_id` over the Stage 1 population for souls/min (`net_worth`), hero
  damage/min (last `stats.player_damage`), objective damage/min (last `stats.boss_damage`), kill participation,
  and −deaths/min. PPS is the mean of the five z-scores. `pps_hero_pctile` and `hero_n` are included.
* Matchups per row: `ally_hero_ids`, `enemy_hero_ids`, `lane_opp_hero_ids`.
* `items`: full Valve purchase history per player, `list<struct{game_time_s, item_id, sold_time_s, consumed,
  upgrade_id}>` (`consumed` = absorbed into an upgrade; `sold_time_s>0 & !consumed` = sold). It also holds ability
  unlock entries, so filter with `patch_assets/<cv>/items.json` `type=='upgrade'`. Present for all matches, including
  those without a replay salt. The Data Lake seems to collapse quick buy→sell round trips that the replay keeps.
* `is_eternus_player` = `player_badge ≥ 111` OR a uniquely name-linked current-leaderboard account. The
  top-1000/region leaderboard extends into Ascendant, so this OR adds Ascendant leaderboard players; for strictly
  Eternus use `player_badge ≥ 111` or `lb_verified` (linked AND ≥ 111).
* `stage1_shortlist.parquet`: one row per match, ranked by its top PPS (or the `--hero` player's PPS), so
  high-PPS losses are included. Carries `demo_url` when a replay salt exists.
  The full Stage 2 run downloads Eternus-average lobbies (`eternus_lobby`) first, then the rest, each ordered by PPS.
* Asset snapshots: `data/patch_assets/<client_version>/{items,heroes,modifiers,client_versions,steam_info_all,mod_flags}.json`.

## Stage 2 → `data/stage2/<table>/client_version=<cv>/part-*.parquet` (ZSTD-12, compacted per partition)

| table | grain | notes |
|---|---|---|
| `matches` | 1/match | `avg_rank` = lobby `average_badge`; `winning_team` 0/1 |
| `item_events` | every buy/sell/upgrade, 12 players | `action` ∈ `buy, upgrade, sell, consumed` (component absorbed into an upgrade at the same tick), `swap`, plus `sell_derived`/`consumed_derived` (1 s precision) for any item that leaves the 1 Hz `upgrade_ids` inventory with no matching boon event within a 3 s lag tolerance; `t_sec` = match clock (pause-excluded, 1/64 s); `net_worth` = `gold_net_worth` at that exact tick (as-of fallback while dead); shop upgrades only |
| `combat_events` | tick-exact | hero→hero damage (`dmg`, `dmg_type` = boon `citadel_type`, `ability_id`) plus kill rows (`is_kill`, `attacker_id` null for non-hero killers, `dmg` null). IDs are `account_id` |
| `state_1hz` | 12 players × each match-clock second | `x,y,z` Int16 game units; `yaw` Int16 degrees [0,360); `hp_pct` UInt8 0–100; `enemy_visible` = this player is shown on the **enemy** team's minimap (boon FOW state); `active_mod_flags` bit set if a modifier in that category was active at any point in `[t_sec, t_sec+1)`; `net_worth` UInt32 = boon `gold_net_worth`, carried forward through dead (pawn-less) seconds |
| `ability_events` | every ability point spend, 12 players | `ability_id` (boon hash), `level` 1–3 = upgrade tier. boon 0.19 emits tier 0–2 even though its docs say 1–3; this is normalised |

`active_mod_flags` bits (the full bit → modifier list per patch is in `stage2/mod_flags/client_version=<cv>.json`):
0 unstoppable, 1 invulnerable (incl. Ethereal Shift), 2 disarm, 3 silence, 4 stun, 5 sleep, 6 immobilize/root/petrify,
7 anti-heal (Healbane, Toxic Bullets, Spirit Burn, Inhibitor), 8 barrier/shield, 9 metal skin, 10 knockdown,
11 slow, 12 curse/hex.

`failed_matches.parquet`: `match_id, error_type (expired|http_error|network|decompress|parse|extract), http_status,
boon_version, message, retryable, failed_at`. Re-runs skip parsed IDs and non-retryable failures (`--retry-failed`
overrides this).

### Zero raw storage

The HTTP body is decompressed as it streams, straight into `/dev/shm/dlcollect-*/<id>.dem`; the compressed bytes are
never written. If tmpfs is missing or short on space, a temp dir is used instead. A `finally` block unlinks `<id>.dem.bz2`
and `<id>.dem` for every match. Each run ends by scanning the temp dirs and `--out-dir` for `*.dem`/`*.dem.bz2`, and
exits non-zero if any are found.
