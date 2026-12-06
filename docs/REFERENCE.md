# deadlock-collector — technical reference

Two-stage, zero-raw-storage collector of slim Eternus telemetry for the current Deadlock patch:
counter-item timing, playstyle shifts, and engage-vs-avoid decisions.

```bash
uv sync
uv run collect.py discover [--sample-dem X.dem]      # Stage 0: verify live schemas/endpoints/versions
uv run collect.py --dry-run                          # Stage 1 + one real replay, prints checks
uv run collect.py --max-demos 100 --workers 3        # full run; idempotent and resumable
# long runs from an agent session: run outside the agent's cgroup so turn teardown can't kill it
systemd-run --user --unit=dlcollect-stage2 --same-dir --collect -p StandardOutput=append:$PWD/data/stage2_run.log \
  -p StandardError=append:$PWD/data/stage2_run.log $(command -v uv) run collect.py --skip-stage1 --flush-every 5
uv run collect.py --hero Haze --wide-patch           # hero focus, widened window
uv run collect.py prioritize [--dry-run] [--tier-a "Victor,Deadman Danny"] [--tier-b "Shiv,Dynamo,Grey Talon,Holliday"]
                                                     # re-order the remaining salted queue around a hero pool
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

### Queue priority (`collect.py prioritize`)

Adds `stage2_tier`/`stage2_rank` to `stage1_shortlist.parquet` (atomic rewrite, no rows dropped). Ranked rows are the
salted matches not yet in `data/stage2` ∪ `data/dryrun/stage2` (and not permanently failed): 1 = Eternus lobby
(avg badge ≥ 111) with a `--tier-a` hero, 2 = Eternus lobby with a `--tier-b` hero, 3 = other Eternus lobbies,
4 = salted lobbies < 111 with pool heroes first. Within tiers 1, 2 and the pool part of tier 4 the key is the best PPS
of the qualifying pool heroes in that match, else the lobby's top PPS. A full run follows `stage2_rank` whenever the
column exists, and skips matches a dry run already parsed.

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

### Opt-in macro tables (`--extract-macro`, default off)

`collect.py --extract-macro` (or `run_stage2(extract_macro=True)`) also loads boon 0.19's `objectives, mid_boss, urn,
rift, flex_slots, sinners_sacrifice` datasets and `summary()["gold_sources"]`. Without the flag none of them are loaded
and the five tables above stay byte-for-byte identical (checked on a real replay); the sink only creates the macro
directories when a frame carries them.

| table | grain | notes |
|---|---|---|
| `soul_events` | player × game snapshot (every 3–5 min + end) × source | cumulative `gold`, `gold_orbs`, `kills`, `damage` per `source_name` (`k_eLaneCreeps`, `k_eNeutrals`, `k_ePlayers`, `k_eBreakable`, `k_eBosses`, `k_eTeamBonus`, `k_eDenies`, …); never sum across snapshots |
| `objective_events` | event | `source` ∈ `objectives` (`walker/barracks/shrine/patron/mid_boss_destroyed`, `patron_phase`), `mid_boss` (spawned/killed/picked_up …), `urn`, `rift` (announce/active/captured/expired), `flex_slots` (`flex_slot_unlocked`), `sinners_sacrifice` (spawned/reset/`payout` = first hit to ≤ 1 HP; the jar floors at 1 HP) |
| `player_macro_1hz` | player × second | unspent `souls`, `spent_souls`, `level`, `has_ultimate_trained`, `ultimate_cooldown_start/end` (engine time), `in_regen_zone`, `in_item_shop`, `has_rejuvenator`, `barrier`, `boon_count` (all-null in cv 6897, logged) |

Not available in boon 0.19.0: per-tick **stamina** (only capacity via `calculate_hero_stats`; StaminaConsumed messages
are not surfaced), so there is no stamina column.

### Zero raw storage

The HTTP body is decompressed as it streams, straight into `/dev/shm/dlcollect-*/<id>.dem`; the compressed bytes are
never written. If tmpfs is missing or short on space, a temp dir is used instead. A `finally` block unlinks `<id>.dem.bz2`
and `<id>.dem` for every match. Each run ends by scanning the temp dirs and `--out-dir` for `*.dem`/`*.dem.bz2`, and
exits non-zero if any are found.

## Analysis layer (`dlanalyze/`, `analyze.py`, `query.py`) → `data/analysis/` (gitignored)

```bash
uv run analyze.py taxonomy --export        # grounded item/hero fact sheets → jobs/taxonomy/<cv>/ (harness agents answer)
uv run analyze.py all                      # taxonomy ingest → telemetry → EQS → attribution ingest (incremental)
uv run analyze.py all --force-telemetry    # drop the telemetry cache (also automatic when TELEMETRY_VERSION changes)
uv run analyze.py status                   # collector progress/ETA, new matches to index, attribution backlog per hero
uv run analyze.py attribute --estimate-cost [--hero-breakdown] [--hero Haze,Venator] [--include-stage1]
uv run analyze.py attribute --export --limit 60 --escalate-unusual [--hero Haze]   # Pre-Buy Evidence Packets
uv run analyze.py attribute --ingest       # validate + upsert buy_attributions.parquet
uv run analyze.py jobs                     # job files still awaiting an agent, with the exact agent prompt
uv run query.py --hero Haze --enemies "Seven,Abrams,Lady Geist,Warden,Dynamo,Vindicta" \
    --lane Seven,Abrams --fed "Seven:Toxic Bullets+Unstoppable" --state even [--no-noob-mode] [--k 20] \
    [--min-matches 8] [--json]
```

**No Anthropic API calls.** The three LLM steps (item taxonomy, hero threat priors, buy attribution) are run by
Claude Code harness subagents. `export` writes self-contained job files: instructions, vocab, output schema, the
facts, and the `result_path` to write. A subagent (Haiku for routine work; Sonnet for `--escalate-unusual` packets)
reads one file and writes a JSON array. `ingest` validates every record:

* taxonomy: buckets/tax ⊆ vocab; slot/tier/cost always come from `items.json`
* attribution: keys match the packet; target heroes ∈ that match's enemies; probabilities 0–1 and summing ≤ 1;
  buckets ⊆ vocab

Invalid or missing taxonomy records fall back to a deterministic keyword heuristic (`source: "heuristic"`).
Attribution is upserted on `(match_id, account_id, item_id, buy_time_s)`, and re-exports skip ingested keys.
`--haiku-model/--sonnet-model` are the model labels written into the job names. Attribution defaults to `--stage2-only`: only buys from matches with replay telemetry (incoming damage by attacker/type, CC seconds, 5-min trade-efficiency shift around the buy, over all fights, pro- or enemy-initiated), because Stage-1-only packets lack that evidence (~1,800 batches for little signal); `--include-stage1` widens it. `--hero a,b` restricts to heroes in your pool. Packets are ordered telemetry → unusual-for-hero → EQS → buy time, so any `--limit N` slice is the highest-value plays.

**Manual taxonomy fixes** live in the version-controlled `dlanalyze/taxonomy_overrides.json` (keys = item name/class/id, `all` or `by_cv`), merged over `item_taxonomy.json` on every regenerate and every load, each applied override logged (`[taxonomy] override cv … · Ethereal Shift: …`). Only `counter_buckets, is_reactive_counter, execution_tax, mechanics_summary, team_redundancy` are overridable and are vocab-checked. A key that matches no name/class_name/id in `patch_assets/<cv>/items.json` (or matches a non-shop item) prints `WARNING taxonomy override key …` to stderr and is skipped. Current overrides: Ethereal Shift, Knockdown; the lockdown escape counters Extra Stamina (T1), Kinetic Dash (T2), Stamina Mastery (T3; class `upgrade_superior_stamina`, there is no "Superior Stamina" shop name) and Warp Stone (T3), all `is_reactive_counter: true` with `hard_cc_lockdown`; and pinned T1 reactive counters Rebuttal and Rusted Barrel.

### Post-download workflow (once `dlcollect-stage2` finishes all 105 replays)

`uv run analyze.py status` is safe to run at any time. It reads `data/stage2_run.log` and `systemctl --user is-active
dlcollect-stage2` (it never restarts the unit) and prints replays done/105, failures and ETA, how many committed matches
are not yet indexed, and the unattributed Stage-2 packets per hero. When it reports `inactive` with 105/105 done:

```bash
uv run analyze.py status                                       # confirm 105/105, 0 NEW-unindexed after the next step
uv run analyze.py all                                          # index all 105 replays: spatial WTE/encounters, granular
                                                               #   damage, threat profiles, playstyle, EQS (incremental)
uv run analyze.py attribute --estimate-cost --stage2-only --hero-breakdown
                                                               # unattributed Stage-2 packets per hero + batches needed
uv run analyze.py attribute --export --stage2-only --hero "<Hero1,Hero2,Hero3>" --escalate-unusual
                                                               # your main pool first; prints one agent prompt per job
#   → run one harness subagent per printed job (Sonnet for [sonnet] jobs, Haiku for [haiku] jobs), each writes
#     results/<job>.json; `uv run analyze.py jobs` re-prints anything still pending
uv run analyze.py attribute --ingest                           # validate + upsert; re-exports skip ingested keys
uv run analyze.py all                                          # refresh EQS/targets with the new attributions
```

Then decide from the `--hero-breakdown` table whether to run the rest of the roster (drop `--hero`, add `--limit N`
to go in priority slices). Records that fail validation (e.g. > 3 targets) stay unattributed and are re-exported on the next
`--export`.

Rules enforced in `dlanalyze/io.py`:

* Stage 1 and Stage 2 items are filtered to `items.json` `type=="upgrade"`.
* `ability_events` keeps the earliest `t_sec` per `(match_id, account_id, ability_id, level)`.
* Stage 2 = `data/stage2` ∪ `data/dryrun/stage2`, and a match counts only once its `matches` row exists.
* `*.tmp` files are never read, and a re-scan runs if compaction swaps files mid-read. This makes it safe to run
  while the collector is writing.
* Pools: `tier1_strict` = `player_badge ≥ 111`; `tier2_fallback` = name-linked leaderboard account with badge < 111.
  The second is used only when Tier 1 has fewer than `--min-matches` rows with Sim ≥ 0.70, or its top-K mean
  Sim < 0.70.
* Wins and losses are never used.
* Section 5 confidence floor: `[S2]` cells show numbers from n ≥ 5, but a full-confidence ENGAGE/AVOID needs n ≥ 15
  of the verdict's own unit (fights for trade verdicts, windows for Eng% verdicts). Below that the cell reads
  `CAREFUL · leans AVOID (low n)` (`--json`: `light: AMBER`, `leans`, `confidence: low`, `confidence_n`, `confidence_basis`).
* Section 4 spatial metrics (isolation, engage range, entry delay, flank angle) use their own neighbourhood: the top 10
  most similar *replayed* high-EQS (EQS ≥ 0.5) rows with Sim ≥ 0.65, Tier-1 only unless fewer than 5 Tier-1 replays
  clear that floor. Spend ratios and first-maxed ability keep the combined top-K. `--json`: `playstyle_replay_nb`.

Verified units (dry-run replay):

* **1 m = 39.37 world units** (Source 2 inches). Flat-ground speed median 247 u/s vs 264 u/s predicted for
  6.7 m/s; melee hits land at a median 198 u (5.0 m).
* `dmg_type`:

  | value | meaning | median hit |
  |---|---|---|
  | 1 | gun | 12 |
  | 2 | spirit (abilities and spirit items) | 15 |
  | 3 | melee | 111 |
  | 7 | resist-ignoring damage, remapped by source (below) | — |

| output | grain | contents |
|---|---|---|
| `item_taxonomy.json` | per cv → item | `slot_type, tier, cost, counter_buckets, is_reactive_counter, execution_tax, mechanics_summary, source` |
| `hero_baseline_threats.json` | per cv → hero | agent `prior` (7 axes, 0–1) shrunk toward telemetry means: `threat = (1−w)·prior + w·observed`, `w = n/(n+5)` |
| `enemy_threat_profiles.parquet` | match × player | raw per-minute rates + 0–1 vector (÷ population p90 once ≥ 60 player-matches, else fixed caps; see the threat axes below) |
| `player_playstyle.parquet` | match × player × phase (`all`, `0-10`, `10-20`, `20+`) | `spend15_{weapon,vitality,spirit}[_ratio]` (owned shop value at 15:00, all Stage 1 players), `first_maxed_ability/_t`; telemetry: `isolation_rate` (nearest alive teammate > 40 m), `engage_range_m`, `flank_angle_deg` (0 = hit the victim's face, 180 = back), `entry_delay_s` (own first damage − fight start; a fight is damage with < 6 s gaps and ≥ 3 heroes), `hero_dmg`, `deaths` |
| `encounters.parquet` | encounter opening, player A vs enemy B | see the encounter definition below |
| `player_eqs.parquet` | match × player | see EQS below |
| `buy_attributions.parquet` | buy | the agent JSON schema (`targets[{hero_id, hero_name, probability, threat_bucket, evidence}]`, `delayed_core_item_guess`, `playstyle_shift_note`) + `model, job, packet_tokens` |

Threat axes in `enemy_threat_profiles.parquet`:

* `gun_sustained`, `melee_pressure`: damage per minute of that type.
* `spirit_burst`: episodes where one hit ≥ 175, or the same attacker→victim deals ≥ 225 in 3.5 s.
* `spirit_tick_dot`: chains of hits ≤ 75 from the same ability, with gaps ≤ 1.5 s, lasting ≥ 3 s.
* `hard_cc_lockdown`: victim seconds with disarm/silence/stun/sleep/immobilize/knockdown/hex bits, credited to
  the attacker(s) who hit them in the preceding 2 s.
* `mobility_airborne`: share of combat-context seconds with z > 4 m above the ±2 s floor, plus 1 s displacements
  over 15 m/s. Combat context = alive and (an alive enemy within 40 m, or own hero damage dealt/taken within ±5 s).
  Zipline transit is excluded: runs of ≥ 2 s at 20.5–24.5 m/s with within-run std ≤ 1 m/s, ±1 s (measured on the
  landed replays: steady 22.0–22.75 m/s, std 0.4, median z 1,227 u vs 384 u overall; ≈4% of alive time).
* Damage types (`dlanalyze/damage.py`): 1/2/3 as-is; any other type (7 so far: Venator's Ira Domini crossbow and
  Consecrating Grenade, Lady Geist's Soul Exchange, Siphon Bullets, Guided Owl, Develop Queen — up to 30% of a
  Venator's damage) is resolved by `ability_id` via `items.json`: weapons and weapon-slot items → gun, abilities and
  other items → spirit (then burst/DoT by hit size and cadence), with pinned `DMG_OVERRIDES`. A warning is logged if
  any attacker has > 1% of its damage unresolved or in a never-seen type.
* `sustain_heal`: positive HP% deltas while in combat (hero damage dealt or taken in the last 5 s).

An encounter (`encounters.parquet`) opens when:

* both heroes are alive with HP ≥ 60%, and
* they are within 40 m, or B is minimap-visible and within 60 m;
* it re-opens after a 3 s gap.

Each encounter carries:

* `numbers`: allies and enemies within 30 m of A → `1v1` / `2v1_adv` / `1v2_disadv` / `teamfight` (≥ 2v2).
* `engaged`: A damaged B within 5 s (A's willingness to engage, used for Eng% and EQS survival).
* `enemy_engaged`: B damaged A within 5 s. `fight_occurred` = `engaged | enemy_engaged`. `initiator` = who landed the first A↔B hit
  (`a` / `b`).
* `trade_eff_10s` = out / (out + in) for A's hero damage over 10 s.
* `died_10s`, `kill_10s`.
* `soul_diff`: net-worth difference.
* `items_a` / `items_b`: owned items, used for Item-Spike Flips.

EQS (`player_eqs.parquet`, 0–1, where 0.5 = typical for the hero):

* Stage 2 rows use `Φ(z(0.35·trade + 0.25·survival + 0.25·(dmg/min + KP) + 0.15·(obj dmg/min + souls/min)))`,
  with each part z-scored within the hero. `trade` = mean `trade_eff_10s` over ALL fights (`fight_occurred`,
  pro- or enemy-initiated, so getting ambushed counts; `n_fights`). `survival` = 1 − weighted deaths per fight: every
  death in `combat_events` counts once (`deaths`), doubled when the victim's latest encounter window in the prior
  60 s was `1v2_disadv`, shrunk toward the population rate with a 20-fight prior. Encounter windows alone catch only
  ~1/3 of deaths.
* Other rows use Stage 1: `Φ(` PPS standardised within the hero `)`.
* `game_state_10m/15m`: ahead / even / behind is ±10% vs the match median. Net worth comes from Stage 2; Stage 1
  uses owned-item value as a proxy.
* `good_engagement` = `eqs ≥ 0.5`.

Attribution triggers: first purchase of a shop item at ≥ 60 s by a pool player with EQS ≥ 0.5, where the item is

* Tier 2+: a reactive counter, bought by < 15% of the hero's players, or bought > 5 min before the hero's median
  time;
* Tier 1: a reactive counter only (Extra Stamina, Rebuttal, Rusted Barrel, …). Ordinary T1 lane fillers are never
  queued, even if they are unusual.
* Escape items (`config.ESCAPE_ITEMS`: Extra Stamina, Kinetic Dash, Stamina Mastery, Warp Stone) stay
  `is_reactive_counter` in the taxonomy, so `query.py` still ranks them as counters. They are only queued when the
  enemy team's mean `hard_cc_lockdown` threat is above the population median (telemetry profiles for replay
  matches, baseline hero priors otherwise; trigger `reactive_counter_vs_cc`) or when the buy is unusual for the hero.

On `--ingest`, a record with more than 3 targets is no longer rejected. The targets are sorted by probability, the top 3
are kept, and a `WARNING … truncated` line is logged once (`truncated_count` in the report).
Each packet (≈ 380–520 tokens) carries:

* buyer, item facts, the hero norm, and the owned-value state;
* each enemy's top threat axes (telemetry or baseline) and its top owned items;
* from replays: damage taken by attacker and type in the last 180 s, deaths in the last 5 min, and hard-CC seconds;
* core items not yet bought;
* the next 3 buys.

`query.py` scores every pool row of `--hero`:

* `Sim = 0.5·cos(enemy threat vectors) + 0.3·anchor + 0.2·state`.
  * The enemy threat vector uses telemetry when present; fed heroes are double-weighted.
  * `anchor` = mean of lane overlap and fed-hero presence + share of the fed items it owned by 20:00. With no
    anchors, lineup overlap is used.
  * `state` scores 1 for an exact `game_state_10m` match and 0.5 for an adjacent one.
* The top-K rows vote with `Sim·EQS`.

It prints five sections:

1. Receipts.
2. Counter-item diff. Lift = weighted neighbourhood pick / hero base pick, shown when ≥ 1.5. The table also gives
   the median minute and targets tagged with their provenance: `[attr n=X]` is the mean probability over X
   harness-agent attributions of that item in the neighbourhood (the whole hero pool when the
   neighbourhood has none), and `[prior]` is the taxonomy bucket × enemy threat prior used when no attributed buy
   exists. The terminal shows `[attr n=X]` only when the attributions are not thin: n ≥ 3 attributed buys AND
   a queried enemy with mean probability ≥ 0.25 (`ATTR_MIN_N`, `ATTR_MIN_SCORE`); otherwise it shows `[prior]`. `--json`: `target_source` (the readout shown), `attributed_n`, `attributed_scope`
   (`nb` | `pool`), `attributed_targets` (kept even when thin), `attributed_top_score`, `prior_targets`. The table also gives the
   delayed core item, the EQS gain (sim-weighted EQS of buyers − non-buyers), and noob drop-in substitutes. A
   drop-in must share a non-scaling counter bucket and have `sub.tier ≤ orig.tier`, a median buy minute within
   ±5 min of the original's, a strictly lower execution tax (passive/simple_active for timing_critical_active,
   passive for simple_active), and ≥ 85% of the original's EQS gain on the same population (`nb` vs `nb`, or
   `hero` vs `hero`). Higher-tier passives that pass the gain test go in the separate `late-game alt` column
   (`Late-game alt (T4): Silencer (…m vs …m, …)`), because their gain is measured only in games that reached that
   timing. `--json` also lists `substitutes_rejected` with the reason for each rejection.
3. Unusual-play alerts.
4. Playstyle shift.
5. Engage/Avoid per enemy. Every light and flip is tagged `[S2]` (replay telemetry) or `[S1]` (metadata-only
   EQS estimate), and `--json` carries `source: "stage2_telemetry" | "stage1_estimate"`.
   * `[S2] 1v1` and `[S2] Group` (`2v1_adv` + `teamfight`; `1v2_disadv` is in neither) use ALL proximity
     encounter windows of the queried hero's high-EQS players (EQS ≥ 0.5), with two metrics:
     * **Eng%** (willingness to engage) = share of all windows, walk-aways included, where the pro dealt damage
       within 5 s (`engaged`). The sample floor is the window count `n_win`, so 2 fights in 20 windows reads as
       low Eng% rather than "too few".
     * **trade / WTE** come from every window where a fight occurred (`fight_occurred` = pro- OR enemy-initiated,
       `enemy_engaged` = the enemy hit the pro within 5 s). Restricting to pro-initiated fights biased trade
       upward (population 1v1: 0.66 engaged-only vs 0.53 all fights; initiators split ~50/50).
     Each metric is compared with the hero's own high-EQS baseline in the same bucket (printed in the section
     header). A shift counts when `|d| ≥ 0.25` (baseline SDs; binomial SD for Eng%) AND `|z| ≥ 1` (standard
     errors). Fewer than 5 windows gives no light. Decision: trade low → AVOID *loses trades*; Eng% low and trade
     high → CAREFUL *selective*; Eng% low otherwise → AVOID *walks away*; trade high → ENGAGE *wins trades*; Eng%
     high with trade known and not low → ENGAGE *takes fights*; else CAREFUL. `--json`: `1v1` / `group` cells with
     `n_win, eng, eng_delta, eng_d, eng_z, n_fight, trade_eff, delta, d, z, wte, light, tag, by_phase`, plus
     `engage_baseline`. Stage 2 EQS trade and the attribution packets' trade shift also use all fights; EQS survival uses every death; `engaged` is kept for Eng%.
   * `[S1] overall` = mean EQS vs that enemy with absolute 0.45/0.55 cutoffs. It is the fallback when `[S2]` is thin.
   * Item-spike flips need the sample floors (`[S2]` ≥ 8 fights (unbiased), `[S1]` ≥ 15 matches, in BOTH the pre-
     and post-item buckets), an effect size `|Δ| ≥ 0.08`, and a colour change. Anything else is shown dimmed as
     `suppressed (reason)` (`flips_suppressed` in `--json`).

## Late-2026 modelling layer

All of it is computed from existing Stage 1 / Stage 2 files and `patch_assets/<cv>`; `uv run analyze.py validate`
prints the checks in one JSON screen.

* **Game constants** (`dlanalyze/gamedata.py`, verified on cv 6897): Boon curve from `heroes.json level_info` (Boon =
  level − 1; the ultimate unlocks at 3,200 souls = Boon 7); the 4,800 category spike from `cost_bonuses`; item
  slot/tier/cost/active/components from `items.json`. Key abilities (`dlanalyze/key_abilities.json`, regenerate with
  `analyze.py key-abilities`) = every hero's ultimate + signatures whose damage events are followed by hard-CC onset
  ≥ 40% of the time (n ≥ 30) — abilities that never deal damage (e.g. pure-CC ults) cannot be detected this way.
* **Shop state** (`item_spend.parquet`, `spike_timing.parquet`): running W/V/S spend of owned items per buy
  (upgrades consume components; sells/consumes applied before same-tick buys), `crosses_4800_spike`, actives and
  occupied slots. New attribution packets carry a `SHOP CONTEXT` line and `investment_spike_filler`; existing
  attributions keep a null.
* **Section 2 guardrail**: primary 4.8k category + median minute (neighbourhood, else hero pool), `✓ helps 4.8k` /
  `⚠ off-color pre-4.8k` for counters within 2 m of it, a 4-active cap warning, and slot pressure (expected held
  items at the first-Flex proxy — median first sustained 10th-slot buy per team — over 9 base slots). Ally
  redundancy: `--allies` / `--ally-items`, plus `team_redundancy` tags (`diminishing`, `shared_utility`) in
  `taxonomy_overrides.json`.
* **Fight zones** (`data/map_assets/city_never_sleeps.json`, asset-API objective positions shifted (−1075, +1075) to
  the replay frame and checked against non-hero deaths): encounters get `fight_zone` ∈ `base_patron > enemy_walker >
  ally_walker > midboss > rift_bridge (≥ 10:00) > open_map` from the pair midpoint, and `team_nw_diff`. Section 5
  `--zone all|open_map|objective`; `zone_breakdown` in `--json`; `⚠ walker-inflated` when the open-map verdict is
  weaker than the all-zones one.
* **Boon & cooldowns**: encounters get `pro_boon, enemy_boon, boon_diff, pro_ult_unlocked, enemy_ult_unlocked` and
  `enemy_last_key_ability_id, secs_since_enemy_key_cd, enemy_key_cd_used_30s`. Section 5 splits < 10:00 fights
  pre/post enemy ult (a flip needs n ≥ 8 each side and |Δ| ≥ 0.08). Cooldown-Wait Rules: among winning pro-initiated
  fights, the share starting ≤ 30 s after an enemy key cast vs that window's exposure — needs ≥ 10 winning engages,
  lift ≥ 1.5, z ≥ 2, ≥ 3 post-cast wins and a post-cast engage win rate ≥ the rest + 5 pp.
* **Pos**: `team_nw_rank_10m/15m` (replay net worth; Stage 1 proxy = owned-item value at t + 60 s, Spearman ≈ 0.72
  vs replay rank), `pos_bucket` core (1–3) / utility (4–6). EQS souls/min is z-scored within (hero, Pos bucket);
  `eqs_unadj` keeps the old score. Section 4 Pos readout and `--pos core|utility|1-6`.
* **Farming** (`analyze.py farming` → `farming_benchmarks.parquet`, `farming_players.parquet`): net worth and souls
  per minute 1–25, idle minutes (alive, out of combat ±5 s, no soul gain), longest idle streak, and after 10:00 the
  share of out-of-combat lane time with 0/1/2+ teammates within 30/45 m (lane = ≤ 25 m from a lane polyline) —
  p25/p50/p75 of high-EQS players per hero × Pos bucket. `query.py --show-farming` prints the table.
* **Self-diff** (`self_diff.py --replay <dem> | --match-id <id> --hero <Hero> [--pos] [--json]`): parses locally with
  the collector's extractor (macro on), then diffs soul pace 5–20 m, idle/crowding, 4.8k timing vs the matchup
  neighbourhood, counter windows (targeted or ≥ 35% neighbourhood pick; late = > median + 2 m; a same-bucket buy
  counts as covered), fight trade overall / open map / objective zones and isolated deaths against the hero's high-EQS
  players. Writes nothing.
* **Respawn timers** in `city_never_sleeps.json` follow the Nov 29/30 patch: small haunts 2:00 / 85 s, crates /
  tough crates / buff containers 3:00 / 165 s, medium haunts 5:00 / 280 s (bounty 85), large haunts 8:00 / 320 s,
  Sinner's Sacrifice 8:00 / 300 s, Soul Urn 10:00 / 300 s.

## Loss & low-performance diagnostics (`dlanalyze/diagnose.py`)

EQS is Φ(z); the diagnostic bands are on the z scale: high = z ≥ +0.5 (EQS ≥ 0.691), low = z ≤ −0.5 (EQS ≤ 0.309).

* `deaths.parquet` (built by `analyze.py all` / `diagnose-build`): every replay death with killer, `zone` (from the
  victim's position 1 s before), `bad_zone` (enemy Walker, Mid-Boss, or Rift bridge while the victim's team leads),
  `numbers` (latest encounter window ≤ 60 s before), nearest alive teammate, `rich_pct` (victim net worth vs the enemy
  team's average; > 0 = Eat-the-Rich respawn penalty), team lead, `respawn_s`, `swing_90` (team net-worth diff
  change over the next 90 s), the incoming-damage bucket and hard-CC seconds of the last 10 s (spirit hits ≤ 75 →
  tick DoT, else burst; ≥ 3 CC seconds → hard_cc_lockdown), and `pre_ult_vs_ult`. `diag_players.parquet`: 3.2k unlock
  time, 5/10 m net worth, early / outnumbered / bad-zone deaths.
* **Section 6 · Pitfalls** (`query.py`, `--json failure_modes`): the 15–20 most similar low-EQS games vs the most
  similar high-EQS games (Tier 1 when it fills the band). Missed counter gaps (reactive, ≥ 25% high-EQS pick, ≥ 15pp
  lower or ≥ 4 m later in low-EQS games), trap buys (≥ 12pp more common in low-EQS games, n ≥ 4), 4.8k spike delay
  and never-reached share, and on replayed games: outnumbered / bad-zone death share, 10 m net worth and 3.2k unlock,
  entry delay and engages into an unspent enemy key ability. High-EQS losses report the share that were team diff.
  Up to 5 bullets, nothing below 5 low-EQS games.
* **`analyze.py diagnose --match-id N --hero H`** (also the tail of `self_diff.py`; replays not in `player_eqs` get a
  Stage-1-formula EQS estimate, ρ ≈ 0.8 vs stored, and the winner from the Patron kill). Outcome class, first match
  wins: `good_game_team_diff` (lost, z ≥ +0.5, ≥ 2 teammates z ≤ −0.5 or teammate mean < −0.35) > `lead_throw` (lost
  after a ≥ +8% team lead at 15:00+; checks Eat-the-Rich deaths, Mid-Boss deaths while leading, Walker / Rift
  overextension in the worst 120 s swing) > `personal_collapse` (z ≤ −0.5) > `outscaled_or_wrong_tempo` (other
  losses); wins → `won`. Root causes are ranked against the 20 most similar high-EQS games of the hero over six
  pillars — lane & Boon curve, counters vs what actually hurt (skipped / > 4 m late, off-target family, duplicated
  team-redundant item, 4.8k delay), fight selection (deaths to Section-5 AVOID matchups, outnumbered, bad zones,
  engages into unspent key abilities), farming & objectives (idle, 3-way crowding, Pos mismatch, objective damage /
  absence), the two highest-impact deaths, lobby context (teammate z, enemy snowball and its lane) — top 5 by score.
  Stage-1-only matches get the item / economy / lobby pillars.
* **Post-mortem packets**: `--explain-export` writes a ~400-token job (`jobs/postmortem/`) for a harness subagent;
  `diagnose --explain-ingest` accepts only answers whose `primary_cause` / `secondary_causes` are packet FACT ids or
  the class, `turning_point_ts` is a packet timestamp, and `actionable_fix_next_game` cites a `[FACT id]` →
  `postmortems.parquet`.
