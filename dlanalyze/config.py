"""Paths, verified units, thresholds and bucket vocab for dlanalyze.

Units (verified on the dry-run replay, see README "Analysis"):
* World units are Source 2 inches: 1 m = 39.37 u. Flat-ground per-second displacement medians 247 u/s vs the
  hero max_move_speed 6.7 m/s = 264 u/s; melee hits land at a median 198 u (5.0 m) attacker->victim distance.
* combat_events.dmg_type (boon citadel_type), hero->hero only: 1 gun (median hit 12), 2 spirit (abilities and
  spirit items, median 15), 3 melee (median 111), 7 other (Venator crossbow / flashbang). 0/4 are non-hero damage.
"""
from __future__ import annotations

from pathlib import Path

DATA = Path("data")
ANALYSIS = DATA / "analysis"
JOBS = ANALYSIS / "jobs"

U_PER_M = 39.37


def m(meters: float) -> float:
    return meters * U_PER_M


DMG_GUN, DMG_SPIRIT, DMG_MELEE, DMG_OTHER = 1, 2, 3, 7
DMG_TYPES = {DMG_GUN: "gun", DMG_SPIRIT: "spirit", DMG_MELEE: "melee", DMG_OTHER: "pure (remapped by source)"}

# active_mod_flags bits (dlcollect.modflags.CATEGORIES order)
MOD_BITS = {"unstoppable": 0, "invulnerable": 1, "disarm": 2, "silence": 3, "stun": 4, "sleep": 5,
            "immobilize": 6, "anti_heal": 7, "barrier": 8, "metal_skin": 9, "knockdown": 10, "slow": 11,
            "curse_hex": 12}
HARD_CC_MASK = sum(1 << MOD_BITS[k] for k in ("disarm", "silence", "stun", "sleep", "immobilize", "knockdown",
                                              "curse_hex"))

# ── pools ────────────────────────────────────────────────────────────────────────────────────────────────────
ETERNUS_MIN_BADGE = 111
MIN_MATCHES_DEFAULT = 8
TIER2_SIM_FLOOR = 0.70
HIGH_SIM = 0.70

# ── threat / counter vocab ───────────────────────────────────────────────────────────────────────────────────
THREAT_AXES = ["gun_sustained", "melee_pressure", "spirit_burst", "spirit_tick_dot", "hard_cc_lockdown",
               "mobility_airborne", "sustain_heal"]
COUNTER_BUCKETS = THREAT_AXES + ["anti_tank_resist_shred", "core_scaling_non_counter"]
EXECUTION_TAX = ["passive", "simple_active", "timing_critical_active"]

# telemetry thresholds
BURST_SINGLE = 175
BURST_WINDOW = 225
BURST_WINDOW_S = 3.5
DOT_MAX_HIT = 75
DOT_MIN_SPAN_S = 3.0
DOT_MAX_GAP_S = 1.5
ISOLATION_M = 40
ENC_RANGE_M = 40
NUMBERS_RANGE_M = 30
ENC_MIN_HP = 60
ENGAGE_S = 5
TRADE_S = 10
AIRBORNE_U = m(4.0)          # z above the local (±2 s) floor
SPEED_BURST_U = m(15.0)      # ≫ sprint (8.3 m/s) in one second: dashes, launches, zip boosts
TELEPORT_U = m(60.0)         # ignore respawn / teleports
COMBAT_MEMORY_S = 5
# mobility de-noising (measured on landed Stage 2: zipline transit = steady 22.0–22.75 m/s runs, std 0.4 m/s)
MOB_ENEMY_RANGE_M = 40
MOB_COMBAT_WINDOW_S = 5
ZIPLINE_SPEED_MS = (20.5, 24.5)
ZIPLINE_RUN_STD = 1.0
ZIPLINE_MIN_RUN = 2
PHASES = [(0, 600, "0-10"), (600, 1200, "10-20"), (1200, 10**6, "20+")]

# normalisation caps for the 0–1 threat vector (raw per-minute rates, ~p90 of an Eternus hero). Replaced by the
# population p90 once ≥ 60 player-matches of telemetry exist.
THREAT_CAPS = {"gun_sustained": 700.0, "melee_pressure": 250.0, "spirit_burst": 750.0, "spirit_tick_dot": 200.0,
               "hard_cc_lockdown": 3.5, "mobility_airborne": 1.5, "sustain_heal": 20.0}

# scoring
EQS_W2 = {"trade": 0.35, "survival": 0.25, "damage_kp": 0.25, "obj_souls": 0.15}
GOOD_EQS = 0.5
STATE_BAND = 0.10            # ±10% of the match median net worth = even

# attribution
UNUSUAL_PICK = 0.15
UNUSUAL_EARLY_S = 300
# escape items stay reactive in the taxonomy (query ranking) but are only attributed vs above-median CC drafts
# (enemy team mean hard_cc_lockdown, telemetry when the match has a replay, else baseline priors) or when unusual
ESCAPE_ITEMS = ("Extra Stamina", "Kinetic Dash", "Stamina Mastery", "Warp Stone")
MAX_TARGETS = 3
PACKET_TOKENS = (350, 500)
CHARS_PER_TOKEN = 3.6
AGENT_BATCH = 20

# query
LIFT_MIN = 1.5
NOOB_GAIN_SHARE = 0.85       # a drop-in noob substitute must keep ≥ 85% of the original's EQS gain (same population)
NOOB_MAX_BUY_GAP_MIN = 5.0   # … and be bought within ±5 min of the original (no late-game survivorship bias)
NOOB_LATE_ALTS = 2           # higher-tier passive alternatives shown separately as "Late-game alt (T<n>)"
EXEC_TAX_RANK = {"passive": 0, "simple_active": 1, "timing_critical_active": 2}
# item-spike flip sample floors
FLIP_MIN_S2 = 8              # Stage-2 telemetry: engaged encounters in BOTH the pre-item and post-item buckets
FLIP_MIN_S1 = 15             # Stage-1 metadata: matches in the flipped (enemy-owns-item) bucket and its complement
ATTR_MIN_N = 3              # [attr n=X] replaces [prior] only with ≥ 3 attributed buys …
ATTR_MIN_SCORE = 0.25        # … whose top queried-enemy mean probability is ≥ 0.25, averaged only over buys whose
ATTR_MIN_PRESENT = 2         # … match had that enemy, which must be ≥ 2 of them
FLIP_MIN_DELTA = 0.08       # |post − pre| (trade efficiency [S2] or EQS [S1]) needed to emit any flip
SRC_S2, SRC_S1 = "stage2_telemetry", "stage1_estimate"
# [S2] engage/avoid calibration: encounters of the hero's high-EQS players (eqs ≥ GOOD_EQS) vs one enemy, compared
# with the same hero's high-EQS mean in the same numbers bucket. d = Δ/σ (effect size), z = Δ/(σ/√n) (evidence).
S2_BUCKETS = {"1v1": ("1v1",), "group": ("2v1_adv", "teamfight")}   # 1v2_disadv is excluded from both
S2_MIN_N = 5
S2_D = 0.25                  # |d| needed to leave CAREFUL …
S2_Z = 1.0                   # … and |z| (≈ 1 SE) so tiny samples stay CAREFUL
S2_CONF_N = 15               # full-confidence ENGAGE/AVOID needs ≥ 15 of the verdict's own unit (fights for trade
                             # verdicts, windows for Eng% verdicts); S2_MIN_N ≤ n < 15 → CAREFUL · leans X (low n)
# Section 4 spatial playstyle metrics: dedicated neighbourhood of replayed high-EQS matches (Stage-1 top-K rarely
# has replays); Tier-2 replays join only if < PLAY_REPLAY_MIN_T1 Tier-1 replays clear the Sim floor
PLAY_REPLAY_K = 10
PLAY_REPLAY_MIN_SIM = 0.65
PLAY_REPLAY_MIN_T1 = 5


def ensure_dirs() -> None:
    for p in (ANALYSIS, JOBS):
        p.mkdir(parents=True, exist_ok=True)
