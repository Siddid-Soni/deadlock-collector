"""Causal buy attribution via Claude Code harness agents (no Anthropic API calls are made from this code).

Triggers: shop-item purchases (first acquisition, t ≥ 60 s) by pool players (tier1_strict, or tier2_fallback) with
EQS ≥ 0.5 where the item is
  * Tier 2+: a reactive counter (taxonomy) or unusual for the hero (< 15% of that hero's players buy it, or bought
    > 5 min before the hero's median time for it);
  * Tier 1: a reactive counter only (Extra Stamina, Rebuttal, Rusted Barrel …), so non-counter lane fillers never
    reach the queue.
  * Escape items (config.ESCAPE_ITEMS: Extra Stamina, Kinetic Dash, Stamina Mastery, Warp Stone) count as reactive
    only when the enemy team's hard_cc_lockdown threat is above the population median; otherwise they are queued
    only when unusual for the hero.
Wins and losses are treated identically.

``export`` writes ~350–500-token Pre-Buy Evidence Packets in batches (jobs/attribution/attr_<model>_NNN.json);
harness subagents write results/<batch>.json; ``ingest`` validates against the packet (enemy ids, vocab,
probabilities) and upserts data/analysis/buy_attributions.parquet keyed by (match_id, account_id, item_id,
buy_time_s). Re-exports skip keys already ingested, so the loop is incremental and idempotent.

Packets exported after the shop-context upgrade also carry a SHOP CONTEXT line (W/V/S category spend before → after
the buy, whether it crosses the 4,800 investment spike, actives after the buy) and an ALLY COUNTERS line (reactive /
team-redundant counters teammates already completed). Agents may set `investment_spike_filler` = true when a cheap
buy's only evident purpose is reaching 4,800 in its category; records ingested before this have it null.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import polars as pl

from . import config as C
from . import damage as D
from . import gamedata as G
from . import io
from . import items_state as IS
from . import taxonomy as T

OUT = C.ANALYSIS / "buy_attributions.parquet"
JOB_DIR = C.JOBS / "attribution"
KEY = ["match_id", "account_id", "item_id", "buy_time_s"]

OUTPUT_SCHEMA = {
    "match_id": "int", "account_id": "int", "item_id": "int", "item_name": "str", "buy_time_s": "int",
    "is_unusual_for_hero": "bool", "trigger_type": "str (copy from packet)",
    "targets": [{"hero_id": "int (must be one of the packet's enemy hero ids)", "hero_name": "str",
                 "probability": "float 0..1 (targets sum <= 1; leave mass unassigned if unsure)",
                 "threat_bucket": "one of COUNTER_BUCKETS", "evidence": "<= 160 chars citing packet facts"}],
    "delayed_core_item_guess": "str item name from the packet's CORE NOT YET BOUGHT line, or null",
    "investment_spike_filler": "bool: true only if SHOP CONTEXT says crosses_4800_spike YES, the item is T1/T2 and the "
                               "packet shows no enemy-specific reason for it (then targets may be empty)",
    "playstyle_shift_note": "<= 200 chars, or empty string",
}

INSTRUCTIONS = (
    "You are a Deadlock analyst attributing WHY a high-rank player bought an item, using ONLY the Pre-Buy Evidence "
    "Packet given for each purchase. Do not use outside knowledge of heroes beyond what the packet states. Win/loss "
    "is unknown and irrelevant. For each packet return one object following OUTPUT_SCHEMA: copy match_id, "
    "account_id, item_id, item_name, buy_time_s, is_unusual_for_hero and trigger_type from the packet; list 0-3 "
    "targets = enemy heroes this buy most plausibly answers, with probability (sum <= 1; put less mass when evidence "
    "is weak; use an empty list for pure scaling buys), the threat_bucket the item answers for that enemy, and "
    "short evidence quoting packet numbers (damage taken, deaths, enemy items, threat scores). "
    "delayed_core_item_guess = the hero-typical core item this buy most likely pushed back (pick from the CORE NOT "
    "YET BOUGHT line) or null. playstyle_shift_note = one short clause if the packet implies a change of plan (e.g. "
    "went defensive vs dive), else \"\". SHOP CONTEXT: when a cheap (T1/T2) buy pushes its category from below "
    "4,800 to 4,800+ (crosses_4800_spike YES) and nothing else in the packet ties it to a specific enemy, it is an "
    "investment-spike filler: set investment_spike_filler true and do NOT invent an enemy-counter justification "
    "(empty targets or low probability). If ALLY COUNTERS shows a teammate already owns the same counter family, say "
    "so in evidence and lower the probability. Write ONLY a JSON array (one object per packet, same order) to RESULT_PATH "
    "with the Write tool. No prose in the file.")


def _mmss(t) -> str:
    t = int(t or 0)
    return f"{t // 60}:{t % 60:02d}"


# ── reference tables ─────────────────────────────────────────────────────────────────────────────────────────
def first_buys() -> pl.DataFrame:
    return (io.stage1_upgrade_buys().group_by("match_id", "account_id", "hero_id", "team", "client_version", "item_id")
            .agg(t_buy=pl.col("t_buy").min()))


def hero_item_norms(fb: pl.DataFrame) -> pl.DataFrame:
    players = io.stage1_players().group_by("hero_id").agg(hero_players=pl.len())
    return (fb.group_by("hero_id", "item_id").agg(buyers=pl.len(), med_t=pl.col("t_buy").median())
            .join(players, on="hero_id").with_columns(pick_rate=pl.col("buyers") / pl.col("hero_players")))


def enemy_cc_high() -> pl.DataFrame:
    """(match_id, team) → enemy_cc_high: the OPPOSING team's mean hard_cc_lockdown threat is above the population
    median. Telemetry profiles (replay matches) are compared with the telemetry median; matches without a replay
    use the enemy heroes' baseline priors compared with the prior median."""
    pr = {h: (v.get("threat") or {}).get("hard_cc_lockdown", 0.0) for h, v in T.hero_threats().items()}
    p = io.stage1_players().select("match_id", "team", "hero_id")
    prior = (p.with_columns(cc=pl.col("hero_id").replace_strict(pr, default=0.0, return_dtype=pl.Float64))
             .group_by("match_id", "team").agg(cc_prior=pl.col("cc").mean()))
    out = prior.with_columns(cc_tele=pl.lit(None, pl.Float64))
    tp = C.ANALYSIS / "enemy_threat_profiles.parquet"
    if tp.exists():
        tele = pl.read_parquet(tp, columns=["match_id", "team", "hard_cc_lockdown"]).group_by("match_id", "team").agg(
            cc_tele=pl.col("hard_cc_lockdown").mean())
        out = prior.join(tele, on=["match_id", "team"], how="left")
    med_t, med_p = out["cc_tele"].median(), out["cc_prior"].median()
    high = (pl.when(pl.col("cc_tele").is_not_null()).then(pl.col("cc_tele") > (med_t if med_t is not None else 9e9))
            .otherwise(pl.col("cc_prior") > med_p))
    # flip the team: a buyer on team t faces the threat of team 1-t
    return out.select("match_id", team=(1 - pl.col("team").cast(pl.Int16)).cast(out["team"].dtype), enemy_cc_high=high)


def candidates(include_tier2: bool = True, stage2_only: bool = True, heroes: list[int] | None = None) -> pl.DataFrame:
    tax = T.taxonomy()
    eqs = pl.read_parquet(C.ANALYSIS / "player_eqs.parquet").select(
        "match_id", "account_id", "pool_tier", "eqs", "eqs_source", "player_badge", "game_state_10m")
    fb = first_buys()
    norms = hero_item_norms(fb)
    reactive = [k for k, v in tax.items() if v["is_reactive_counter"]]
    c = (fb.filter(pl.col("t_buy") >= 60).filter(pl.col("item_id").is_in(list(tax)))
         .join(eqs, on=["match_id", "account_id"])
         .filter(pl.col("eqs") >= C.GOOD_EQS)
         .filter(pl.col("pool_tier").is_not_null() if include_tier2 else pl.col("pool_tier") == "tier1_strict")
         .join(norms.select("hero_id", "item_id", "pick_rate", "med_t", "buyers"), on=["hero_id", "item_id"], how="left"))
    c = c.with_columns(
        is_reactive=pl.col("item_id").is_in(reactive),
        unusual_pick=pl.col("pick_rate") < C.UNUSUAL_PICK,
        unusual_timing=(pl.col("buyers") >= 10) & (pl.col("t_buy") < pl.col("med_t") - C.UNUSUAL_EARLY_S))
    tier = {k: int(v.get("tier") or 0) for k, v in tax.items()}
    c = c.with_columns(item_tier=pl.col("item_id").replace_strict(tier, default=0, return_dtype=pl.Int8))
    # T2+ : reactive counter OR unusual for the hero.  T1 : reactive counters only (Extra Stamina, Rebuttal, Rusted
    # Barrel …); ordinary T1 lane fillers are dropped even when "unusual", they carry almost no causal signal.
    # escape items count as reactive only vs an above-median CC draft (otherwise they need to be unusual)
    escape = [k for k, v in tax.items() if v["name"] in C.ESCAPE_ITEMS]
    c = c.join(enemy_cc_high(), on=["match_id", "team"], how="left").with_columns(
        enemy_cc_high=pl.col("enemy_cc_high").fill_null(False))
    c = c.with_columns(is_reactive=pl.col("is_reactive") & (~pl.col("item_id").is_in(escape) | pl.col("enemy_cc_high")))
    c = c.filter(pl.when(pl.col("item_tier") >= 2)
                 .then(pl.col("is_reactive") | pl.col("unusual_pick") | pl.col("unusual_timing"))
                 .when(pl.col("item_id").is_in(escape))
                 .then(pl.col("is_reactive") | pl.col("unusual_pick") | pl.col("unusual_timing"))
                 .otherwise(pl.col("is_reactive")))
    c = c.with_columns(
        is_unusual_for_hero=pl.col("unusual_pick") | pl.col("unusual_timing"),
        trigger_type=pl.concat_str([pl.when(pl.col("is_reactive")).then(
                                        pl.when(pl.col("item_id").is_in(escape)).then(pl.lit("reactive_counter_vs_cc"))
                                        .otherwise(pl.lit("reactive_counter"))),
                                    pl.when(pl.col("unusual_pick")).then(pl.lit("unusual_pick")),
                                    pl.when(pl.col("unusual_timing")).then(pl.lit("unusual_timing"))],
                                   separator="+", ignore_nulls=True),
        has_telemetry=pl.col("match_id").is_in(list(io.stage2_match_ids())))
    if stage2_only:
        c = c.filter(pl.col("has_telemetry"))
    if heroes:
        c = c.filter(pl.col("hero_id").is_in(heroes))
    return c.rename({"t_buy": "buy_time_s"})


# ── evidence packets ─────────────────────────────────────────────────────────────────────────────────────────
class PacketBuilder:
    def __init__(self):
        self.tax = T.taxonomy()
        self.threat = T.hero_threats()
        self.names = io.hero_names()
        self.players = io.stage1_players()
        self.buys = io.stage1_upgrade_buys()
        self.fb = first_buys()
        self.norms = hero_item_norms(self.fb)
        self.cost = {k: v["cost"] for k, v in self.tax.items()}
        tp = C.ANALYSIS / "enemy_threat_profiles.parquet"
        self.tele_threat = pl.read_parquet(tp) if tp.exists() else None
        self.combat = D.classify(io.stage2("combat_events"))[0]
        p = C.ANALYSIS / "encounters.parquet"
        self.enc = pl.read_parquet(p) if p.exists() else None
        self.state = io.stage2("state_1hz")
        self.eqs = pl.read_parquet(C.ANALYSIS / "player_eqs.parquet")
        sp = IS.load()
        self.spend = {}
        if sp is not None:
            for r in sp.filter(pl.col("source") == "stage1").iter_rows(named=True):
                self.spend[(r["match_id"], r["account_id"], r["item_id"], int(r["t_sec"]))] = r
        self.jump = G.spike_jump()

    def _owned(self, mid: int, acct: int, t: float) -> list[int]:
        b = self.buys.filter((pl.col("match_id") == mid) & (pl.col("account_id") == acct) & (pl.col("t_buy") <= t)
                             & (pl.col("t_gone").is_null() | (pl.col("t_gone") > t)))
        return b["item_id"].to_list()

    def _threat_str(self, mid: int, acct: int, hero: int) -> tuple[str, str]:
        vec, src = None, "baseline"
        if self.tele_threat is not None:
            r = self.tele_threat.filter((pl.col("match_id") == mid) & (pl.col("account_id") == acct))
            if r.height:
                vec, src = {ax: float(r[ax][0]) for ax in C.THREAT_AXES}, "telemetry"
        if vec is None:
            vec = (self.threat.get(hero) or {}).get("threat") or {}
        top = sorted(vec.items(), key=lambda kv: -kv[1])[:3]
        return ", ".join(f"{k.replace('_', ' ')} {v:.2f}" for k, v in top), src

    def build(self, row: dict) -> dict:
        mid, acct, hero, team, item, t = (row["match_id"], row["account_id"], row["hero_id"], row["team"],
                                          row["item_id"], float(row["buy_time_s"]))
        me = self.players.filter((pl.col("match_id") == mid) & (pl.col("account_id") == acct)).row(0, named=True)
        it = self.tax[item]
        lane = ", ".join(self.names.get(h, str(h)) for h in (me["lane_opp_hero_ids"] or []))
        badge = me["player_badge"]
        lines = [
            f"BUY match {mid} acct {acct} | {self.names.get(hero, hero)} | badge {badge} ({row['pool_tier']}) | "
            f"EQS {row['eqs']:.2f} ({row['eqs_source']}) | lane vs {lane or '?'}",
            f"ITEM {it['name']} (id {item}; {it['slot_type']} T{it['tier']} {it['cost']} souls) at {_mmss(t)} "
            f"[{int(t)} s] | trigger {row['trigger_type']} | counters {it['counter_buckets']} | "
            f"{it['execution_tax']} | {it['mechanics_summary'][:80]}",
        ]
        sc = self.spend.get((mid, acct, item, int(t)))
        spike = bool(sc and sc["crosses_4800_spike"])
        if sc:
            sl = sc["slot"]
            j = (f" ({sl} bonus {self.jump[sl][0]:g}%→{self.jump[sl][1]:g}%)" if spike and sl in self.jump else "")
            lines.append(f"SHOP CONTEXT: W/V/S spend {sc['weapon_before']}/{sc['vitality_before']}/{sc['spirit_before']}"
                         f" → {sc['weapon_after']}/{sc['vitality_after']}/{sc['spirit_after']} | crosses_4800_spike "
                         f"{'YES' if spike else 'no'}{j} | {sl} {sc['category_spend_before']}→"
                         f"{sc['category_spend_after']} | actives after buy {sc['actives_after_buy']}/4 | slots "
                         f"{sc['occupied_slots']}")
        pr, mt = row.get("pick_rate"), row.get("med_t")
        lines.append(f"HERO NORM: {(pr or 0) * 100:.0f}% of {self.names.get(hero)} players buy it"
                     + (f", median {_mmss(mt)} ({(t - mt) / 60:+.1f} min vs this buy)" if mt is not None else ""))
        # game state at buy (owned-item value proxy, all 12 players)
        ms = self.players.filter(pl.col("match_id") == mid)
        vals = {r["account_id"]: sum(self.cost.get(i, 0) for i in self._owned(mid, r["account_id"], t))
                for r in ms.iter_rows(named=True)}
        rank = sorted(vals.values(), reverse=True).index(vals[acct]) + 1
        team_v = sum(v for a, v in vals.items() if ms.filter(pl.col("account_id") == a)["team"][0] == team)
        lines.append(f"STATE @buy: owned-item value {vals[acct]} (rank {rank}/12); team item value {team_v} vs enemy "
                     f"{sum(vals.values()) - team_v}")
        # enemies
        enemies = ms.filter(pl.col("team") != team)
        lines.append("ENEMIES (hero id | name | top threat axes | key items owned at buy):")
        enemy_ids = []
        for r in enemies.iter_rows(named=True):
            eh = r["hero_id"]
            enemy_ids.append(eh)
            ts, src = self._threat_str(mid, r["account_id"], eh)
            own = sorted(self._owned(mid, r["account_id"], t), key=lambda i: -self.cost.get(i, 0))[:2 if row.get("has_telemetry") else 3]
            names = ", ".join(self.tax[i]["name"] for i in own if i in self.tax)
            lines.append(f" - {eh} | {self.names.get(eh, eh)} | {ts} ({src}) | {names or '-'}")
        # teammates' completed counters (reactive or team-redundant families) at the buy
        ally_own = []
        for r in ms.filter((pl.col("team") == team) & (pl.col("account_id") != acct)).iter_rows(named=True):
            for i in self._owned(mid, r["account_id"], t):
                tx = self.tax.get(i)
                if tx and (tx.get("team_redundancy") or (tx["is_reactive_counter"] and "sustain_heal" in tx["counter_buckets"])):
                    ally_own.append({"hero": self.names.get(r["hero_id"], r["hero_id"]), "item": tx["name"],
                                     "family": tx.get("team_redundancy") or "reactive",
                                     "same_family_as_buy": bool(set(tx["counter_buckets"]) & set(it["counter_buckets"])
                                                                - {"core_scaling_non_counter"})})
        lines.append("ALLY COUNTERS OWNED: " + ("; ".join(
            f"{a['hero']}: {a['item']} ({a['family']}{', same family' if a['same_family_as_buy'] else ''})"
            for a in ally_own) or "-"))
        # telemetry: damage taken + deaths before the buy
        if row.get("has_telemetry") and self.combat.height:
            cb = self.combat.filter((pl.col("match_id") == mid) & (pl.col("victim_id") == acct)
                                    & (pl.col("t_sec") < t) & (pl.col("t_sec") >= t - 180))
            dmg = cb.filter(~pl.col("is_kill") & pl.col("attacker_id").is_not_null())
            if dmg.height:
                hero_of = dict(zip(ms["account_id"].to_list(), ms["hero_id"].to_list()))
                agg = (dmg.group_by("attacker_id", "dmg_type").agg(d=pl.col("dmg").sum()).sort("d", descending=True)
                       .head(4))
                parts = [f"{self.names.get(hero_of.get(a), a)} {C.DMG_TYPES.get(dt, 'unresolved') if dt != 7 else 'pure'} {d}"
                         for a, dt, d in agg.iter_rows()]
                lines.append("DMG TAKEN last 180 s: " + "; ".join(parts))
            ks = self.combat.filter((pl.col("match_id") == mid) & (pl.col("victim_id") == acct) & pl.col("is_kill")
                                    & (pl.col("t_sec") < t) & (pl.col("t_sec") >= t - 300))
            if ks.height:
                hero_of = dict(zip(ms["account_id"].to_list(), ms["hero_id"].to_list()))
                lines.append("DEATHS last 5 min: " + "; ".join(
                    f"{_mmss(tt)} by {self.names.get(hero_of.get(a), 'non-hero')}" for tt, a in
                    ks.select("t_sec", "attacker_id").iter_rows()))
            cc = self.state.filter((pl.col("match_id") == mid) & (pl.col("account_id") == acct)
                                   & (pl.col("t_sec") < t) & (pl.col("t_sec") >= t - 180)
                                   & ((pl.col("active_mod_flags") & C.HARD_CC_MASK) != 0)).height
            lines.append(f"HARD CC on buyer last 180 s: {cc} s")
            if self.enc is not None:
                fc = "fight_occurred" if "fight_occurred" in self.enc.columns else "engaged"
                e = self.enc.filter((pl.col("match_id") == mid) & (pl.col("account_id") == acct) & pl.col(fc))
                pre = e.filter((pl.col("t_sec") >= t - 300) & (pl.col("t_sec") < t))
                post = e.filter((pl.col("t_sec") > t) & (pl.col("t_sec") <= t + 300))
                f = lambda d: (f"{d['trade_eff_10s'].mean():.2f} (n{d.height}, died {int(d['died_10s'].sum())})"
                               if d.height and d['trade_eff_10s'].drop_nulls().len() else f"- (n{d.height})")
                lines.append(f"TRADE EFF all fights (pro- or enemy-initiated) 5 min before → after buy: "
                             f"{f(pre)} → {f(post)}")
        # core items the hero usually has by now that this player has not bought yet
        hn = self.norms.filter((pl.col("hero_id") == hero) & (pl.col("pick_rate") >= 0.4) & (pl.col("med_t") <= t + 120))
        mine = set(self.fb.filter((pl.col("match_id") == mid) & (pl.col("account_id") == acct)
                                  & (pl.col("t_buy") < t))["item_id"].to_list())
        missing = hn.filter(~pl.col("item_id").is_in(list(mine)) & pl.col("item_id").is_in(list(self.tax))).sort(
            "pick_rate", descending=True).head(4)
        later = self.fb.filter((pl.col("match_id") == mid) & (pl.col("account_id") == acct)
                               & (pl.col("t_buy") > t)).sort("t_buy")
        lt = dict(zip(later["item_id"].to_list(), later["t_buy"].to_list()))
        lines.append("CORE NOT YET BOUGHT: " + ("; ".join(
            f"{self.tax[i]['name']} ({p * 100:.0f}% pick, med {_mmss(m)}, this player "
            f"{'bought ' + _mmss(lt[i]) if i in lt else 'never'})" for i, p, m in
            missing.select("item_id", "pick_rate", "med_t").head(3).iter_rows()) or "-"))
        lines.append("NEXT 3 BUYS: " + (", ".join(f"{self.tax[i]['name']} {_mmss(tt)}" for i, tt in
                                                   later.select("item_id", "t_buy").head(3).iter_rows() if i in self.tax) or "-"))
        text = "\n".join(lines)
        trig = row["trigger_type"] + ("+crosses_4800" if spike else "")
        return {"match_id": mid, "account_id": acct, "item_id": item, "item_name": it["name"],
                "buy_time_s": int(t), "is_unusual_for_hero": bool(row["is_unusual_for_hero"]),
                "trigger_type": trig, "enemy_hero_ids": enemy_ids, "crosses_4800_spike": spike,
                "ally_counters_already_owned": ally_own, "packet": text}


def _done_keys() -> set[tuple]:
    if not OUT.exists():
        return set()
    return set(pl.read_parquet(OUT).select(KEY).iter_rows())


def _ordered(c: pl.DataFrame) -> pl.DataFrame:
    """Highest value first: replay telemetry, then unusual-for-hero, then EQS (so any --limit slice is top-value)."""
    return c.sort(["has_telemetry", "is_unusual_for_hero", "eqs", "buy_time_s"], descending=[True, True, True, False])


def estimate(c: pl.DataFrame, sample: int = 25) -> dict:
    pb = PacketBuilder()
    s = _ordered(c).head(sample)
    toks = [len(pb.build(r)["packet"]) / C.CHARS_PER_TOKEN for r in s.iter_rows(named=True)]
    per = sum(toks) / max(len(toks), 1)
    n = c.height
    instr = len(INSTRUCTIONS + json.dumps(OUTPUT_SCHEMA)) / C.CHARS_PER_TOKEN
    batches = -(-n // C.AGENT_BATCH)
    out_tok = 170
    n_s2 = len(io.stage2_match_ids())
    per_match = (c.filter(pl.col("has_telemetry")).height / n_s2) if n_s2 else None
    proj = {}
    if per_match is not None:
        for m in (100, 105):
            pk = round(per_match * m)
            proj[m] = {"packets": pk, "agent_batches": -(-pk // C.AGENT_BATCH)}
    return {"stage2_matches_landed": n_s2, "packets_per_stage2_match": round(per_match, 1) if per_match else None,
            "projection": proj,
            "candidates": n, "tier1": int((c["pool_tier"] == "tier1_strict").sum()),
            "unusual": int(c["is_unusual_for_hero"].sum()), "with_telemetry": int(c["has_telemetry"].sum()),
            "already_ingested": len(_done_keys()), "packet_tokens_mean": round(per),
            "packet_tokens_range": [round(min(toks)), round(max(toks))] if toks else None,
            "agent_batches": batches, "input_tokens": round(n * per + batches * (instr + 400)),
            "output_tokens": n * out_tok}


def hero_breakdown(c: pl.DataFrame) -> pl.DataFrame:
    """Per hero: triggered buys, already ingested, still unattributed (split into Sonnet-escalated unusual vs
    Haiku routine), and the harness batches a full `--export --escalate-unusual --hero <name>` pass would need."""
    done = _done_keys()
    names = io.hero_names()
    c = c.with_columns(done=pl.struct(KEY).map_elements(lambda s: tuple(s.values()) in done, return_dtype=pl.Boolean))
    todo = ~pl.col("done")
    g = (c.group_by("hero_id").agg(
        matches=pl.col("match_id").n_unique(), triggered=pl.len(), attributed=pl.col("done").sum(),
        unattributed=todo.sum(), open_unusual=(todo & pl.col("is_unusual_for_hero")).sum(),
        open_reactive=(todo & pl.col("is_reactive")).sum())
        .with_columns(hero=pl.col("hero_id").replace_strict(names, default="?", return_dtype=pl.String),
                      sonnet_batches=(pl.col("open_unusual") + C.AGENT_BATCH - 1) // C.AGENT_BATCH,
                      haiku_batches=(pl.col("unattributed") - pl.col("open_unusual") + C.AGENT_BATCH - 1) // C.AGENT_BATCH)
        .sort(["unattributed", "hero"], descending=[True, False]))
    return g.select("hero", "matches", "triggered", "attributed", "unattributed", "open_unusual", "open_reactive",
                    "sonnet_batches", "haiku_batches")


def export(c: pl.DataFrame, limit: int | None, escalate_unusual: bool, haiku_model: str, sonnet_model: str,
           batch: int = C.AGENT_BATCH) -> list[Path]:
    (JOB_DIR / "results").mkdir(parents=True, exist_ok=True)
    for p in JOB_DIR.glob("attr_*.json"):                      # drop stale, never-answered job files
        if not (JOB_DIR / "results" / p.name).exists():
            p.unlink()
    done = _done_keys()
    c = _ordered(c).filter(~pl.struct(KEY).map_elements(lambda s: tuple(s.values()) in done,
                                                        return_dtype=pl.Boolean))
    if limit:
        c = c.head(limit)
    pb = PacketBuilder()
    packets = [pb.build(r) for r in c.iter_rows(named=True)]
    groups = {haiku_model: [p for p in packets if not (escalate_unusual and p["is_unusual_for_hero"])],
              sonnet_model: [p for p in packets if escalate_unusual and p["is_unusual_for_hero"]]}
    stamp = time.strftime("%Y%m%d%H%M%S")
    paths = []
    for model, ps in groups.items():
        for i in range(0, len(ps), batch):
            name = f"attr_{model}_{stamp}_{i // batch:03d}.json"
            res = (JOB_DIR / "results" / name).resolve()
            io.write_json({"model": model, "instructions": INSTRUCTIONS.replace("RESULT_PATH", str(res)),
                           "result_path": str(res), "COUNTER_BUCKETS": C.COUNTER_BUCKETS,
                           "OUTPUT_SCHEMA": OUTPUT_SCHEMA, "packets": ps[i:i + batch]}, JOB_DIR / name)
            paths.append(JOB_DIR / name)
    return paths


def _validate(r: dict, pk: dict, names: dict[int, str]) -> tuple[dict | None, str | None]:
    """→ (record, None) | (record, warning) | (None, rejection reason)."""
    try:
        rec = {k: pk[k] for k in ("match_id", "account_id", "item_id", "item_name", "buy_time_s",
                                  "is_unusual_for_hero", "trigger_type")}
        for k in ("match_id", "account_id", "item_id", "buy_time_s"):
            if int(r.get(k, -1)) != int(pk[k]):
                return None, f"{k} mismatch"
        tg = r.get("targets")
        if not isinstance(tg, list):
            return None, "targets"
        warn = None
        if len(tg) > C.MAX_TARGETS:                            # keep the top 3 by probability instead of rejecting
            tg = sorted(tg, key=lambda x: -float(x.get("probability", 0) or 0))
            warn = (f"{len(tg)} targets truncated to top {C.MAX_TARGETS} by probability (dropped "
                    + ", ".join(f"{x.get('hero_name', x.get('hero_id'))} {x.get('probability')}" for x in tg[C.MAX_TARGETS:]) + ")")
            tg = tg[:C.MAX_TARGETS]
        targets = []
        for x in tg:
            h = int(x.get("hero_id", -1))
            if h not in pk["enemy_hero_ids"]:
                return None, f"target hero {h} not an enemy"
            pr = float(x.get("probability", -1))
            if not 0 <= pr <= 1:
                return None, "probability range"
            if x.get("threat_bucket") not in C.COUNTER_BUCKETS:
                return None, f"bucket {x.get('threat_bucket')}"
            targets.append({"hero_id": h, "hero_name": names.get(h, str(h)), "probability": pr,
                            "threat_bucket": x["threat_bucket"], "evidence": str(x.get("evidence", ""))[:200]})
        tot = sum(t["probability"] for t in targets)
        if tot > 1.05:
            return None, f"probabilities sum {tot:.2f}"
        dc = r.get("delayed_core_item_guess")
        sf = r.get("investment_spike_filler")
        rec |= {"targets": targets, "delayed_core_item_guess": dc if isinstance(dc, str) and dc.strip() else None,
                "playstyle_shift_note": str(r.get("playstyle_shift_note") or "")[:240],
                # only packets that carried SHOP CONTEXT can claim it; older records stay null
                "investment_spike_filler": (bool(sf) if isinstance(sf, bool) else None) if "crosses_4800_spike" in pk
                else None}
        return rec, warn
    except (TypeError, ValueError, AttributeError) as e:
        return None, f"type error {e}"


def ingest(log=print) -> dict:
    names = io.hero_names()
    rows, rejected, missing, warned = [], {}, [], []
    already = _done_keys()
    for job in sorted(JOB_DIR.glob("attr_*.json")):
        res = JOB_DIR / "results" / job.name
        if not res.exists():
            missing.append(job.name)
            continue
        spec = json.loads(job.read_text())
        try:
            data = json.loads(res.read_text())
        except json.JSONDecodeError as e:
            rejected[job.name] = f"invalid json: {e}"
            continue
        by_key = {(p["match_id"], p["account_id"], p["item_id"], p["buy_time_s"]): p for p in spec["packets"]}
        for r in data if isinstance(data, list) else []:
            try:
                k = (int(r["match_id"]), int(r["account_id"]), int(r["item_id"]), int(r["buy_time_s"]))
            except (KeyError, TypeError, ValueError):
                rejected.setdefault(job.name, []).append("bad key")
                continue
            pk = by_key.get(k)
            if not pk:
                rejected.setdefault(job.name, []).append(f"unknown key {k}")
                continue
            rec, msg = _validate(r, pk, names)
            if rec is None:
                rejected.setdefault(job.name, []).append(f"{k}: {msg}")
                continue
            if msg:
                warned.append(f"{job.name} {k}: {msg}")
                if k not in already:                           # warn once, when the record is first ingested
                    log(f"[attribution] WARNING {job.name} {k} {rec['item_name']}: {msg}")
            rec |= {"model": spec["model"], "job": job.name, "packet_tokens": round(len(pk["packet"]) / C.CHARS_PER_TOKEN)}
            rows.append(rec)
    schema = {"match_id": pl.UInt64, "account_id": pl.UInt32, "item_id": pl.UInt32, "item_name": pl.String,
              "buy_time_s": pl.UInt32, "is_unusual_for_hero": pl.Boolean, "trigger_type": pl.String,
              "targets": pl.List(pl.Struct({"hero_id": pl.UInt8, "hero_name": pl.String, "probability": pl.Float64,
                                            "threat_bucket": pl.String, "evidence": pl.String})),
              "delayed_core_item_guess": pl.String, "playstyle_shift_note": pl.String,
              "investment_spike_filler": pl.Boolean, "model": pl.String,
              "job": pl.String, "packet_tokens": pl.UInt32}
    new = pl.DataFrame(rows, schema=schema) if rows else pl.DataFrame(schema=schema)
    new = new.with_columns(ingested_at=pl.lit(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())))
    if OUT.exists():
        old = pl.read_parquet(OUT)
        new = pl.concat([old.join(new.select(KEY), on=KEY, how="anti"), new], how="diagonal_relaxed")
    new = new.unique(KEY, keep="last")
    io.write_parquet(new, OUT)
    rep = {"ingested_now": len(rows), "total": new.height, "awaiting_results": missing,
           "rejected": {k: (v if isinstance(v, str) else v[:5]) for k, v in rejected.items()},
           "rejected_count": sum(1 if isinstance(v, str) else len(v) for v in rejected.values()),
           "truncated_count": len(warned)}
    log(f"[attribution] {rep}")
    return rep
