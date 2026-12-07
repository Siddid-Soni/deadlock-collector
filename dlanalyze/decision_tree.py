"""Hero decision-tree compiler: the existing data/analysis tables → one scannable 3-Gate Build & Playstyle tree.

Hero-wide (no matchup query): every number comes from the hero's Eternus pool rows in player_eqs.parquet (Tier 1
strict + Tier 2 name-linked, or Tier 1 only with tier1_only=True), optionally filtered to Pos core/utility.
No downloads, no LLM calls. The Engine from query.py is reused for taxonomy, threat priors, [S2] engage/avoid
verdicts, Boon-7 flips and cooldown-wait rules, so the tree and query.py always agree on definitions.

  Header & spine  ability max order (Stage 2 ability_events), primary 4.8k category + median minute, Pos 1–3 vs 4–6,
                  0–10 m / 10–20 m farming pace (farming_benchmarks.parquet)
  Gate 1 (0–10 m) highest-pick, positive-EQS early items in buy order; 4.8k crossers; trap buys (more common in
                  EQS z ≤ −0.5 games than z ≥ +0.5 games) and off-color pre-4.8k traps
  Gate 2 (10–20 m) high-EQS reactive counters grouped by threat bucket: median minute, EQS delta when the enemy team
                  is heavy on that axis, execution tax + passive/simple drop-in, ally redundancy, [attr]/[prior] targets
  Gate 3 (20 m+)  late high-EQS buys and 20+ playstyle / fight-zone trade split by game state at 15 m
  Cheat sheet     full-confidence [S2] ENGAGE / AVOID matchups, Boon-7 flips, cooldown-wait rules, hero-wide pitfalls
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import polars as pl

from . import config as C
from . import diagnose as D
from . import farming as F
from . import gamedata as G
from . import io
from .decision import ALLY_COMMON_PICK, Engine, Query

EQS_HIGH, EQS_LOW = D.EQS_HIGH, D.EQS_LOW        # Φ(±0.5): EQS z ≥ +0.5 / ≤ −0.5
GATE1_MAX_MIN = 10.0
GATE1_WINDOW_MIN = 11.0                         # spine items: median first buy ≤ 11 m (0–10 m + the 4.8k overshoot)
GATE1_MIN_PICK = 0.25                            # … picked in ≥ 25% of z ≥ +0.5 games
GATE1_STAPLE = 0.70                              # ≥ 70% of z ≥ +0.5 games: staple, EQS gain is uninformative (few non-buyers)
GATE1_TOP = 6
SOFT_TRAP_HP = 0.50                              # a trap that pros still buy ≥ 50% of the time is a "soft" trap
NEG_EQS = -0.05                                  # ⚠ neg EQS marker
NEAR_CORE_PICK = 0.75                            # Gate 2 reactive item picked in ≥ 75% of high-EQS games → ★ near-core
ZONE_GAP_PG = 0.5                                # bad death zone: low − high ≥ 0.5 deaths/game (and ≥ 1.5× high)
OPEN_MAP_GAP_PG = 1.5                            # open-map survival gap: low − high ≥ 1.5 deaths/game
CHEAT_TOP = 8
STATE_MIN_N = 5
GATE2_MAX_MIN = 25.0                             # reactive counters bought later than this belong to Gate 3
GATE2_MIN_N = 3
GATE2_MIN_PICK = 0.05
GATE2_PER_BUCKET = 4
GATE3_MIN_T = 1200
GATE3_MIN_N = 3
GATE3_TOP = 6
GATE3_SPECIFIC_PP = 0.10
ZONE_MIN_FIGHTS = 15
SPIKE_CROSS_SHOW = 0.20                          # mark an item ★ when ≥ 20% of its buys complete a 4.8k category
ABILITY_MIN_PLAYERS = 8
TREE_BUCKETS = ["gun_sustained", "spirit_burst", "spirit_tick_dot", "hard_cc_lockdown", "sustain_heal",
                "mobility_airborne", "melee_pressure"]
LIGHT = {"GREEN": "ENGAGE", "AMBER": "CAREFUL", "RED": "AVOID"}


@dataclass
class TreeOpts:
    hero: int
    pos: str = "all"                              # all | core | utility
    tier1_only: bool = False
    allies: list[int] = field(default_factory=list)


def _pct(x: float | None) -> str:
    return "-" if x is None else f"{x:.0%}"


def _num(x, nd=1, sign=False) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "-"
    return f"{x:+.{nd}f}" if sign else f"{x:.{nd}f}"


def _table(head: list[str], rows: list[list]) -> str:
    out = ["| " + " | ".join(head) + " |", "|" + "|".join("---" for _ in head) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


class TreeBuilder:
    def __init__(self, o: TreeOpts, eng: Engine | None = None):
        self.o = o
        self.eng = eng or Engine()
        e = self.eng
        self.hn = e.hname(o.hero)
        others = sorted(h for h in e.names if h != o.hero)
        self.q = Query(hero=o.hero, enemies=others, pos=None if o.pos == "all" else o.pos, k=20,
                       allies=list(o.allies))
        rows = e._pos_filter(e.eqs.filter((pl.col("hero_id") == o.hero) & pl.col("pool_tier").is_not_null()), self.q)
        if o.tier1_only:
            rows = rows.filter(pl.col("pool_tier") == "tier1_strict")
        if rows.is_empty():
            raise SystemExit(f"no Eternus pool rows for {self.hn}" + (f" at --pos {o.pos}" if o.pos != "all" else ""))
        self.rows = rows.with_columns(sim=pl.lit(1.0), w=pl.col("eqs"))
        self.good = self.rows.filter(pl.col("eqs") >= C.GOOD_EQS)
        self.hi = self.rows.filter(pl.col("eqs") >= EQS_HIGH)
        self.lo = self.rows.filter(pl.col("eqs") <= EQS_LOW)
        self.key = ["match_id", "account_id"]
        self.prim = None

    # ── shared helpers ───────────────────────────────────────────────────────────────────────────────────────
    def item_stats(self, rows: pl.DataFrame, t_min: float | None = None, t_max: float | None = None) -> pl.DataFrame:
        """Per item over `rows`: buyers n, pick rate, median first-buy minute and EQS gain (mean EQS of buyers −
        non-buyers). Buy-time limits restrict which first buys count."""
        fb = self.eng.fb.join(rows.select(*self.key, "eqs"), on=self.key)
        if t_min is not None:
            fb = fb.filter(pl.col("t_buy") >= t_min)
        if t_max is not None:
            fb = fb.filter(pl.col("t_buy") <= t_max)
        N, S = rows.height, float(rows["eqs"].sum())
        g = fb.group_by("item_id").agg(n=pl.len(), med=pl.col("t_buy").median() / 60, se=pl.col("eqs").sum())
        return g.with_columns(
            pick=pl.col("n") / max(N, 1),
            gain=pl.when((pl.col("n") >= 3) & (N - pl.col("n") >= 3))
            .then(pl.col("se") / pl.col("n") - (S - pl.col("se")) / (N - pl.col("n")))).filter(
            pl.col("item_id").is_in(list(self.eng.tax)))

    def _hilo(self) -> pl.DataFrame:
        h = self.item_stats(self.hi).select("item_id", hp="pick", hn="n", hmed="med")
        l_ = self.item_stats(self.lo).select("item_id", lp="pick", ln="n", lmed="med")
        return h.join(l_, on="item_id", how="full", coalesce=True).with_columns(
            [pl.col(c).fill_null(0) for c in ("hp", "lp", "hn", "ln")])

    def tx(self, i: int) -> dict:
        return self.eng.tax.get(int(i), {})

    # ── header & spine ───────────────────────────────────────────────────────────────────────────────────────
    def ability_order(self) -> dict:
        ult = G.ultimates().get(self.o.hero)
        src, ab = "stage2 ability_events", None
        try:
            ab = io.stage2("ability_events").filter(pl.col("hero_id") == self.o.hero)
        except Exception:                                # noqa: BLE001 - no Stage 2 yet
            ab = None
        pop = self.good
        if ab is not None:
            ab = ab.join(pop.select(*self.key), on=self.key)
            if ab.select(*self.key).unique().height < ABILITY_MIN_PLAYERS:
                ab = None
        if ab is None:                                   # fall back to Stage 1 item-history ability points
            src = "stage1 ability points"
            ab = io.stage1_ability_points().filter(pl.col("hero_id") == self.o.hero).join(
                pop.select(*self.key), on=self.key)
        mx = (ab.filter(pl.col("level") >= 3).group_by(*self.key, "ability_id").agg(t=pl.col("t_sec").min())
              .sort("t"))
        seqs = mx.group_by(*self.key, maintain_order=True).agg(order=pl.col("ability_id"))
        n_players = ab.select(*self.key).unique().height
        name = lambda a: io.item_name(a) + (" (ult)" if a == ult else "")  # noqa: E731
        firsts = seqs.with_columns(first=pl.col("order").list.first(), sec=pl.col("order").list.get(1, null_on_oob=True))
        fc = firsts["first"].value_counts().sort("count", descending=True)
        top2 = (firsts.filter(pl.col("sec").is_not_null())
                .group_by("first", "sec").len().sort("len", descending=True).head(1))
        per = mx.group_by("ability_id").agg(n=pl.len(), med=pl.col("t").median() / 60).sort("med")
        out = {"source": src, "players": n_players, "maxed_any": seqs.height,
               "first_max": [{"ability": name(a), "share": c / max(seqs.height, 1)} for a, c in fc.head(3).iter_rows()],
               "modal_pair": None,
               "per_ability": [{"ability": name(a), "maxed_by": n / max(n_players, 1), "median_min": m}
                               for a, n, m in per.iter_rows()]}
        if top2.height:
            a, b, n = top2.row(0)
            out["modal_pair"] = {"order": [name(a), name(b)], "share": n / max(seqs.height, 1)}
        return out

    def header(self) -> dict:
        e = self.eng
        prim = e._primary_spike(self.good, None) or e._primary_spike(self.rows, None)
        self.prim = prim
        rk = self.rows.filter(pl.col("team_nw_rank_15m").is_not_null())["team_nw_rank_15m"].to_numpy()
        pos = None
        if len(rk):
            pos = {"core": float((rk <= 3).mean()), "utility": float((rk >= 4).mean()), "n": len(rk),
                   "by_pos": {k: float((rk == k).mean()) for k in range(1, 7)}}
        farm = F.hero_summary(self.o.hero, self.o.pos) or F.hero_summary(self.o.hero, "all")
        return {"pool": {"rows": self.rows.height, "tier1": int((self.rows["pool_tier"] == "tier1_strict").sum()),
                         "replays": int((self.rows["eqs_source"] == "stage2").sum()), "good": self.good.height,
                         "hi": self.hi.height, "lo": self.lo.height},
                "abilities": self.ability_order(), "spike": prim, "pos": pos, "farm": farm}

    # ── Gate 1 ───────────────────────────────────────────────────────────────────────────────────────────────
    def _cross_share(self) -> dict[int, float]:
        sp = self.eng.spend
        if sp is None:
            return {}
        x = sp.filter((pl.col("source") == "stage1") & (pl.col("hero_id") == self.o.hero)).join(
            self.rows.select(pl.col("match_id").cast(pl.Int64), pl.col("account_id").cast(pl.Int64)), on=self.key)
        g = x.group_by("item_id").agg(c=pl.col("crosses_4800_spike").mean())
        return dict(g.iter_rows())

    def gate1(self) -> dict:
        st = self.item_stats(self.rows)
        hl = self._hilo()
        st = st.join(hl.select("item_id", "hp", "lp", "ln"), on="item_id", how="left")
        cross = self._cross_share()
        prim = self.prim
        early = st.filter(pl.col("med") <= GATE1_WINDOW_MIN).with_columns(
            [pl.col(c).fill_null(0) for c in ("hp", "lp", "ln")])
        trap_x = ((pl.col("lp") - pl.col("hp")) >= D.TRAP_PICK_GAP) & (pl.col("ln") >= D.TRAP_MIN_N)
        spine = (early.filter(~trap_x & (pl.col("hp") >= GATE1_MIN_PICK)
                              & ((pl.col("hp") >= GATE1_STAPLE) | (pl.col("gain") > 0)))
                 .sort("hp", descending=True).head(GATE1_TOP).sort("med"))
        rows = []
        for r in spine.iter_rows(named=True):
            tx = self.tx(r["item_id"])
            flags = []
            c = cross.get(r["item_id"], 0.0)
            if c >= SPIKE_CROSS_SHOW:
                flags.append(f"★ completes 4.8k {tx['slot_type']} in {c:.0%} of buys")
            if (prim and tx["slot_type"] != prim["category"] and r["med"] <= prim["median_min"] and tx["tier"] >= 2
                    and r["hp"] < GATE1_STAPLE):
                flags.append("⚠ off-color pre-4.8k")
            if r["hp"] >= GATE1_STAPLE:
                flags.append("staple")
            elif r["gain"] is not None and r["gain"] <= NEG_EQS:
                flags.append("⚠ neg EQS")
            rows.append({"item": tx["name"], "slot": tx["slot_type"], "tier": tx["tier"], "pick": r["pick"],
                         "med": r["med"], "gain": r["gain"], "hp": r["hp"], "lp": r["lp"], "flags": flags,
                         "active": bool(self.eng.meta.get(r["item_id"], {}).get("is_active"))})
        # trap buys: early (≤ 12 m) items ≥ TRAP_PICK_GAP more common in z ≤ −0.5 games than z ≥ +0.5 games
        traps, off = [], []
        for r in st.filter(pl.col("med") <= GATE1_WINDOW_MIN + 1).iter_rows(named=True):
            tx = self.tx(r["item_id"])
            gap = (r["lp"] or 0) - (r["hp"] or 0)
            if gap >= D.TRAP_PICK_GAP and (r["ln"] or 0) >= D.TRAP_MIN_N:
                traps.append({"item": tx["name"], "slot": tx["slot_type"], "tier": tx["tier"], "lp": r["lp"],
                              "hp": r["hp"], "ln": r["ln"], "med": r["med"], "gain": r["gain"],
                              "soft": r["hp"] >= SOFT_TRAP_HP})
            elif (prim and tx["slot_type"] != prim["category"] and r["med"] <= prim["median_min"]
                  and r["pick"] >= 0.10 and (gap > 0 or (r["gain"] is not None and r["gain"] < 0))):
                off.append({"item": tx["name"], "slot": tx["slot_type"], "pick": r["pick"], "med": r["med"],
                            "gain": r["gain"], "lp": r["lp"], "hp": r["hp"]})
        spike_item = None
        if prim and cross:
            cand = [(cross.get(r["item_id"], 0) * r["pick"], r["item_id"]) for r in st.iter_rows(named=True)
                    if self.tx(r["item_id"]).get("slot_type") == prim["category"]]
            if cand:
                spike_item = self.tx(max(cand)[1]).get("name")
        return {"spine": rows, "traps": sorted(traps, key=lambda t: -(t["lp"] - t["hp"]))[:6],
                "off_color": sorted(off, key=lambda t: -t["pick"])[:3], "spike_item": spike_item}

    # ── Gate 2 ───────────────────────────────────────────────────────────────────────────────────────────────
    def _threat_cols(self) -> pl.DataFrame:
        rv = self.eng._row_vecs(self.rows)
        recs = [{"match_id": k[0], "account_id": k[1], **{ax: float(v[i]) for i, ax in enumerate(C.THREAT_AXES)}}
                for k, v in rv.items()]
        return self.rows.join(pl.DataFrame(recs, schema_overrides={"match_id": pl.UInt64, "account_id": pl.UInt32}),
                              on=self.key)

    def _attr_targets(self) -> dict[int, dict]:
        a = self.eng.attr
        if a is None or not a.height:
            return {}
        a = a.join(self.rows.select(*self.key, "enemy_hero_ids"), on=self.key)
        out: dict[int, dict] = {}
        for item, targets, enemies in a.select("item_id", "targets", "enemy_hero_ids").iter_rows():
            e = out.setdefault(item, {"n": 0, "p": {}, "present": {}})
            e["n"] += 1
            for h in set(enemies or []):
                e["present"][h] = e["present"].get(h, 0) + 1
            for t in targets or []:
                e["p"][t["hero_id"]] = e["p"].get(t["hero_id"], 0.0) + t["probability"]
        return out

    def _targets(self, item: int, bucket: str, attr: dict) -> str:
        e = attr.get(item)
        if e and e["n"] >= C.ATTR_MIN_N:
            sc = sorted(((e["p"].get(h, 0.0) / n, n, h) for h, n in e["present"].items()
                         if n >= C.ATTR_MIN_PRESENT), reverse=True)
            ok = [(s, n, h) for s, n, h in sc if s >= C.ATTR_MIN_SCORE][:3]
            if ok:
                return f"[attr n={e['n']}] " + ", ".join(f"{self.eng.hname(h)} {s:.2f} ({n})" for s, n, h in ok)
        pri = sorted(((v.get("threat", {}).get(bucket, 0.0), h) for h, v in self.eng.threat.items()
                      if h != self.o.hero), reverse=True)[:3]
        thin = f" · attr n={e['n']} thin" if e else ""
        return "[prior] " + ", ".join(f"{self.eng.hname(h)} {s:.2f}" for s, h in pri) + thin

    def _family(self, tx: dict) -> str | None:
        return tx.get("team_redundancy") or ("shared_utility" if tx.get("is_reactive_counter")
                                             and tx.get("counter_buckets") == ["sustain_heal"] else None)

    def _ally_note(self, item: int, fam: str | None) -> str:
        if not fam:
            return "-"
        same = [k for k, v in self.eng.tax.items() if self._family(v) == fam]
        pool = self.eng.eqs.filter(pl.col("pool_tier").is_not_null() & (pl.col("hero_id") != self.o.hero))
        n_h = dict(pool.group_by("hero_id").len().iter_rows())
        b = (self.eng.fb.filter(pl.col("item_id").is_in(same)).join(pool.select(*self.key), on=self.key)
             .group_by("hero_id", "match_id", "account_id").len().group_by("hero_id").len())
        rates = sorted(((c / n_h[h], h) for h, c in b.iter_rows() if n_h.get(h, 0) >= 10), reverse=True)
        allies = [h for h in self.o.allies] if self.o.allies else None
        common = [(r, h) for r, h in rates if r >= ALLY_COMMON_PICK and (allies is None or h in allies)][:3]
        fam_items = ", ".join(sorted({self.eng.iname(k) for k in same}))
        rule = "diminishing stack" if fam == "diminishing" else "one team copy covers it"
        who = "; skip if " + ", ".join(f"{self.eng.hname(h)} ({r:.0%})" for r, h in common) + " is on your team" \
            if common else ""
        return f"⚠ {fam}: {rule} ({fam_items}){who}"

    def gate2(self) -> dict:
        rows_t = self._threat_cols()
        good_t = rows_t.filter(pl.col("eqs") >= C.GOOD_EQS)
        st_good = self.item_stats(good_t)
        reactive = [k for k, v in self.eng.tax.items() if v.get("is_reactive_counter")]
        sel = st_good.filter(pl.col("item_id").is_in(reactive) & (pl.col("n") >= GATE2_MIN_N)
                             & (pl.col("pick") >= GATE2_MIN_PICK) & (pl.col("med") <= GATE2_MAX_MIN))
        attr = self._attr_targets()
        heavy_cache: dict[str, pl.DataFrame] = {}
        heavy_stats: dict[str, pl.DataFrame] = {}
        all_stats = self.item_stats(rows_t)

        def gain_in(item: int, bucket: str) -> tuple[float | None, str, int]:
            if bucket not in heavy_cache:
                med = float(rows_t[bucket].median())
                heavy_cache[bucket] = rows_t.filter(pl.col(bucket) >= med)
                heavy_stats[bucket] = self.item_stats(heavy_cache[bucket])
            for scope, stt in (("heavy", heavy_stats[bucket]), ("all", all_stats)):
                r = stt.filter(pl.col("item_id") == item)
                if r.height and r["gain"][0] is not None:
                    return float(r["gain"][0]), scope, int(r["n"][0])
            return None, "-", 0

        branches: dict[str, list] = {}
        for r in sel.sort("pick", descending=True).iter_rows(named=True):
            tx = self.tx(r["item_id"])
            bks = [b for b in tx["counter_buckets"] if b in TREE_BUCKETS]
            if not bks:
                continue
            bk = bks[0]
            g, gsc, gn = gain_in(r["item_id"], bk)
            fallback = "-"
            if tx["execution_tax"] != "passive":
                rank = C.EXEC_TAX_RANK
                best = None
                for k2, t2 in self.eng.tax.items():
                    if (k2 == r["item_id"] or bk not in t2.get("counter_buckets", [])
                            or rank[t2["execution_tax"]] >= rank[tx["execution_tax"]] or t2["tier"] > tx["tier"]):
                        continue
                    s2 = st_good.filter(pl.col("item_id") == k2)
                    if not s2.height or s2["n"][0] < GATE2_MIN_N or abs(s2["med"][0] - r["med"]) > C.NOOB_MAX_BUY_GAP_MIN:
                        continue
                    g2, _, _ = gain_in(k2, bk)
                    if g2 is None or (g is not None and g > 0 and g2 < C.NOOB_GAIN_SHARE * g):
                        continue
                    if best is None or g2 > best[0]:
                        best = (g2, t2["name"], t2["execution_tax"], float(s2["med"][0]))
                fallback = (f"{best[1]} ({best[2].replace('_', ' ')}, {best[3]:.0f}m, EQS {best[0]:+.2f})" if best
                            else "none clears 85% of gain")
            branches.setdefault(bk, []).append({
                "item": tx["name"], "tier": tx["tier"], "slot": tx["slot_type"], "pick": r["pick"], "n": r["n"],
                "med": r["med"], "gain": g, "gain_scope": gsc, "tax": tx["execution_tax"], "fallback": fallback,
                "also": [b for b in bks[1:]], "early": r["med"] < GATE1_MAX_MIN,
                "ally": self._ally_note(r["item_id"], self._family(tx)),
                "targets": self._targets(r["item_id"], bk, attr)})
        for bk in branches:
            branches[bk] = branches[bk][:GATE2_PER_BUCKET]
        return {"branches": {b: branches[b] for b in TREE_BUCKETS if b in branches}, "n_good": good_t.height}

    # ── Gate 3 ───────────────────────────────────────────────────────────────────────────────────────────────
    def gate3(self) -> dict:
        out = {"states": {}, "playstyle": {}, "zones": {}}
        g = self.good
        by = {s: g.filter(pl.col("game_state_15m") == s) for s in ("ahead", "behind")}
        st = {s: self.item_stats(x, t_min=GATE3_MIN_T).filter(pl.col("n") >= GATE3_MIN_N) for s, x in by.items()}
        for s, other in (("ahead", "behind"), ("behind", "ahead")):
            cmp = by[other].height >= STATE_MIN_N
            o = dict(st[other].select("item_id", "pick").iter_rows())
            rows = []
            for r in (st[s].sort("pick", descending=True).head(GATE3_TOP).iter_rows(named=True)
                      if by[s].height >= STATE_MIN_N else []):
                tx = self.tx(r["item_id"])
                d = (r["pick"] - o.get(r["item_id"], 0.0)) if cmp else None
                rows.append({"item": tx["name"], "slot": tx["slot_type"], "tier": tx["tier"], "pick": r["pick"],
                             "med": r["med"], "delta_vs_other": d, "specific": d is not None and d >= GATE3_SPECIFIC_PP,
                             "reactive": tx.get("is_reactive_counter")})
            out["states"][s] = {"n": by[s].height, "items": rows, "compared": cmp}
        # playstyle (20+ phase, replayed high-EQS games)
        pl_ = self.eng.play
        if pl_ is not None:
            p = pl_.filter((pl.col("hero_id") == self.o.hero) & (pl.col("phase") == "20+")
                           & pl.col("isolation_rate").is_not_null())
            for s, x in by.items():
                y = p.join(x.select(*self.key), on=self.key)
                out["playstyle"][s] = {"n": y.height, **{c: (float(y[c].mean()) if y.height else None)
                                                         for c in ("isolation_rate", "engage_range_m", "entry_delay_s")}}
            y = p.join(g.select(*self.key), on=self.key)
            out["playstyle"]["all"] = {"n": y.height, **{c: (float(y[c].mean()) if y.height else None)
                                                         for c in ("isolation_rate", "engage_range_m", "entry_delay_s")}}
        # fight-zone trade skew, 20+ fights (any numbers), high-EQS
        enc = self.eng.enc
        if enc is not None and "fight_zone" in enc.columns:
            e = enc.filter((pl.col("hero_id") == self.o.hero) & (pl.col("t_sec") >= GATE3_MIN_T)
                           & pl.col("fight_occurred") & pl.col("trade_eff_10s").is_not_null()).with_columns(
                won=~pl.col("died_10s") & (pl.col("kill_10s") | (pl.col("trade_eff_10s") > 0.5)))
            for s, x in by.items():
                y = e.join(x.select(*self.key), on=self.key)
                z = y.group_by("fight_zone").agg(n=pl.len(), trade=pl.col("trade_eff_10s").mean(),
                                                 wte=pl.col("won").mean(), died=pl.col("died_10s").mean())
                out["zones"][s] = {r["fight_zone"]: r for r in z.iter_rows(named=True)}
        return out

    # ── combat & pitfalls ────────────────────────────────────────────────────────────────────────────────────
    def combat(self) -> dict:
        e = self.eng
        enemies = [h for h in self.q.enemies if self.rows.filter(pl.col("enemy_hero_ids").list.contains(h)).height]
        q = Query(hero=self.o.hero, enemies=enemies, pos=self.q.pos, k=20)
        ea, base = e.traffic_light(q, self.rows)
        engage, avoid, lowconf, flips = [], [], [], []
        for row in ea:
            for bk in C.S2_BUCKETS:
                c = row.get(bk)
                if not c or not c.get("light"):
                    continue
                item = {"enemy": row["enemy"], "bucket": "1v1" if bk == "1v1" else "Group", "tag": c.get("tag", ""),
                        "eng": c.get("eng"), "eng_delta": c.get("eng_delta"), "trade": c.get("trade_eff"),
                        "delta": c.get("delta"), "wte": c.get("wte"), "n_fight": c.get("n_fight"),
                        "n_win": c.get("n_win"), "basis": c.get("confidence_basis"), "cn": c.get("confidence_n"),
                        "strength": abs(c.get("d") or 0) + abs(c.get("eng_d") or 0)}
                if c.get("confidence") == "high" and c["light"] == "GREEN":
                    engage.append(item)
                elif c.get("confidence") == "high" and c["light"] == "RED":
                    avoid.append(item)
                elif c.get("leans"):
                    lowconf.append(item | {"leans": LIGHT[c["leans"]]})
            for f in row.get("flips", []):
                if f.get("kind") == "ult_unlock":
                    flips.append({"enemy": row["enemy"]} | f)
        cd_rules, _ = e.cooldown_wait(e.s2_encounters(q), enemies)
        return {"engage": sorted(engage, key=lambda x: -x["strength"]), "avoid": sorted(avoid, key=lambda x: -x["strength"]),
                "lowconf": sorted(lowconf, key=lambda x: -x["strength"])[:4], "flips": flips, "cooldown": cd_rules,
                "baseline": {k: v for k, v in base.items() if k in C.S2_BUCKETS}}

    def pitfalls(self) -> dict:
        out = {"n_hi": self.hi.height, "n_lo": self.lo.height, "bullets": [], "gaps": [], "zones": None}
        sig = []
        if self.hi.height >= D.FAIL_MIN_N and self.lo.height >= D.FAIL_MIN_N:
            for r in self._hilo().iter_rows(named=True):
                tx = self.tx(r["item_id"])
                if tx and r["lp"] - r["hp"] >= D.TRAP_PICK_GAP and r["ln"] >= D.TRAP_MIN_N:
                    sig.append(((r["lp"] - r["hp"]) / D.TRAP_PICK_GAP,
                                f"**Trap buy — {tx['name']}** ({tx['slot_type']} T{tx['tier']}): {r['lp']:.0%} of low-EQS "
                                f"games vs {r['hp']:.0%} of high-EQS", "trap"))
                if not tx.get("is_reactive_counter") or r["hp"] < D.GAP_PICK_MIN:
                    continue
                drop = r["hp"] - r["lp"]
                late = (r["lmed"] - r["hmed"]) if (r["lmed"] is not None and r["hmed"] is not None and r["ln"] >= 3) else None
                if drop >= D.GAP_PICK_DROP or (late is not None and late >= D.GAP_LATE_MIN):
                    why = f"high-EQS {r['hp']:.0%} vs low-EQS {r['lp']:.0%} pick"
                    if late is not None and late >= D.GAP_LATE_MIN:
                        why += f"; bought {late:+.1f} m later in low-EQS games ({r['hmed']:.1f}→{r['lmed']:.1f} m)"
                    bk = ", ".join(b for b in tx["counter_buckets"] if b != "core_scaling_non_counter")
                    mag = max(drop / D.GAP_PICK_DROP, (late or 0) / D.GAP_LATE_MIN)
                    sig.append((mag, f"**Missed counter — {tx['name']}** ({bk}): {why}", "gap"))
        # death zones: low- vs high-EQS deaths per game by zone (replayed games)
        dp = C.ANALYSIS / "deaths.parquet"
        if dp.exists():
            d = pl.read_parquet(dp).filter(pl.col("hero_id") == self.o.hero)
            ids = io.stage2_match_ids()
            h2 = self.hi.filter(pl.col("match_id").is_in(list(ids)))
            l2 = self.lo.filter(pl.col("match_id").is_in(list(ids)))
            out["zones"] = {"n_hi": h2.height, "n_lo": l2.height}
            if h2.height >= D.FAIL_MIN_N and l2.height >= D.FAIL_MIN_N:
                dh, dl = d.join(h2.select(*self.key), on=self.key), d.join(l2.select(*self.key), on=self.key)
                zh = dict(dh["zone"].value_counts().iter_rows())
                zl = dict(dl["zone"].value_counts().iter_rows())
                rows = []
                for z in sorted(set(zh) | set(zl)):
                    a, b = zh.get(z, 0) / h2.height, zl.get(z, 0) / l2.height
                    rows.append({"zone": z, "hi_pg": a, "lo_pg": b, "diff": b - a})
                out["zones"]["by_zone"] = rows
                out["zones"]["deaths_pg"] = [dh.height / h2.height, dl.height / l2.height]
                for r in rows:
                    if r["zone"] == "open_map":
                        if r["diff"] >= OPEN_MAP_GAP_PG:
                            sig.append((r["diff"] / OPEN_MAP_GAP_PG,
                                        f"**Open-map survival gap**: {r['lo_pg']:.1f} open-map deaths/game in low-EQS "
                                        f"games vs {r['hi_pg']:.1f} in high-EQS ({r['diff']:+.1f}) — general "
                                        f"positioning/over-extension, not one bad objective", "open_map"))
                    elif r["diff"] >= ZONE_GAP_PG and r["lo_pg"] >= 1.5 * max(r["hi_pg"], 0.01):
                        sig.append((r["diff"] / ZONE_GAP_PG, f"**Bad death zone — {r['zone']}**: {r['lo_pg']:.1f} deaths/game "
                                    f"in low-EQS games vs {r['hi_pg']:.1f} in high-EQS", "zone"))
                o = lambda x: float((x["numbers"] == "1v2_disadv").mean()) if x.height else None  # noqa: E731
                oh, ol = o(dh), o(dl)
                if oh is not None and ol is not None and ol - oh >= 0.08:
                    sig.append(((ol - oh) / 0.1, f"**Caught outnumbered**: {ol:.0%} of low-EQS deaths are 1v2 vs "
                                f"{oh:.0%} for high-EQS", "outnumbered"))
                bh = float(dh["bad_zone"].mean()) if dh.height else None
                bl = float(dl["bad_zone"].mean()) if dl.height else None
                if bh is not None and bl is not None and bl - bh >= 0.06:
                    sig.append(((bl - bh) / 0.1, f"**Bad-zone deaths** (enemy Walker / Mid-Boss / Rift while leading): "
                                f"{bl:.0%} of low-EQS deaths vs {bh:.0%}", "bad_zone"))
        kinds = {}
        for mag, txt, kind in sorted(sig, key=lambda x: -x[0]):
            if mag < 1.0 or kinds.get(kind, 0) >= (2 if kind == "trap" else 3):
                continue
            kinds[kind] = kinds.get(kind, 0) + 1
            out["bullets"].append(txt)
            if len(out["bullets"]) >= 5:
                break
        return out

    def build(self) -> dict:
        h = self.header()
        return {"hero": self.hn, "opts": self.o, "header": h, "gate1": self.gate1(), "gate2": self.gate2(),
                "gate3": self.gate3(), "combat": self.combat(), "pitfalls": self.pitfalls()}


# ── Markdown ─────────────────────────────────────────────────────────────────────────────────────────────────
def render(t: dict) -> str:
    h, o = t["header"], t["opts"]
    P = h["pool"]
    L = [f"# {t['hero']} — 3-Gate Build & Playstyle Decision Tree", ""]
    pos_lbl = {"all": "all positions", "core": "Pos 1–3 (core)", "utility": "Pos 4–6 (utility)"}[o.pos]
    L.append(f"*Eternus pool: {P['rows']} games ({P['tier1']} Tier-1{'' if o.tier1_only else ', rest name-linked Tier-2'}), "
             f"{P['replays']} with replay telemetry · {pos_lbl} · high-EQS (≥ 0.5) {P['good']} · "
             f"z ≥ +0.5 {P['hi']} vs z ≤ −0.5 {P['lo']}. Wins/losses never used.*")
    L += ["", "## Spine", ""]
    ab = h["abilities"]
    fm = " · ".join(f"{x['ability']} {x['share']:.0%}" for x in ab["first_max"])
    L.append(f"- **Max order** ({ab['source']}, {ab['players']} high-EQS players): first max → {fm or '-'}")
    if ab["modal_pair"]:
        mp = ab["modal_pair"]
        L.append(f"  - most common opening: **{' → '.join(mp['order'])}** ({mp['share']:.0%})")
    per = " · ".join(f"{x['ability']} {x['median_min']:.1f}m ({x['maxed_by']:.0%})" for x in ab["per_ability"])
    L.append(f"  - median minute each ability hits max (share of players who max it): {per}")
    sp = h["spike"]
    if sp:
        L.append(f"- **Primary 4.8k spike: {sp['category'].upper()}** — median {sp['median_min']:.1f} min "
                 f"({sp['share']:.0%} of {sp['n']} high-EQS games cross 4,800 there first)"
                 + (f"; usual completing buy: **{t['gate1']['spike_item']}**" if t['gate1'].get('spike_item') else ""))
    if h["pos"]:
        p = h["pos"]
        L.append(f"- **Farm priority**: Pos 1–3 core **{p['core']:.0%}** / Pos 4–6 utility **{p['utility']:.0%}** "
                 f"(n{p['n']}; " + " ".join(f"P{k} {v:.0%}" for k, v in p["by_pos"].items()) + ")")
    f = h["farm"]
    if f:
        n10, n20 = f["nw"][10], f["nw"][20]
        if n10[1] and n20[1]:
            L.append(f"- **Farm pace** (high-EQS replays, {f['pos_bucket']}, n{f['n']}): "
                     f"0–10 m **{n10[1] / 10:,.0f} souls/min** → {n10[1]:,.0f} @10m (p25–p75 {n10[0]:,.0f}–{n10[2]:,.0f}); "
                     f"10–20 m **{(n20[1] - n10[1]) / 10:,.0f} souls/min** → {n20[1]:,.0f} @20m "
                     f"(p25–p75 {n20[0]:,.0f}–{n20[2]:,.0f}); idle min p50 {f['idle_min_0_10'][0]:.1f} (0–10) / "
                     f"{f['idle_min_10_20'][0]:.1f} (10–20)")

    g1 = t["gate1"]
    L += ["", "## Gate 1 — Core Spine (0–10 m)", "",
          "Buy in this order: the early items (median first buy ≤ 11 m) most picked in z ≥ +0.5 games, sorted by "
          "median buy minute. Kept if a staple (≥ 70% of those games, where EQS gain is uninformative) or EQS gain > 0, "
          "and never if they meet the trap rule below.", ""]
    L.append(_table(["#", "item", "slot/T", "pick", "med min", "EQS gain", "z+ / z− pick", "notes"],
                    [[i + 1, r["item"] + (" ⚡" if r["active"] else ""), f"{r['slot']}/{r['tier']}", _pct(r["pick"]),
                      _num(r["med"]), _num(r["gain"], 2, True), f"{_pct(r['hp'])} / {_pct(r['lp'])}",
                      "; ".join(r["flags"]) or "-"] for i, r in enumerate(g1["spine"])]))
    if g1["traps"]:
        L += ["", "**Trap buys** (≥ 12 pp more common in z ≤ −0.5 games than z ≥ +0.5 games):"]
        L += [f"- {'◐ soft' if x['soft'] else '✗'} **{x['item']}** ({x['slot']} T{x['tier']}, {x['med']:.1f}m): low-EQS "
              f"{x['lp']:.0%} vs high-EQS {x['hp']:.0%} (n{x['ln']})"
              + (" — pros still buy it; delay or skip, don't rush it" if x["soft"] else "") for x in g1["traps"]]
    if g1["off_color"]:
        L += ["", "**Off-color pre-4.8k traps** (bought before the spike, not in the spike color, and worse for EQS):"]
        L += [f"- ⚠ {x['item']} ({x['slot']}, {x['med']:.1f}m, pick {x['pick']:.0%}): EQS gain {_num(x['gain'], 2, True)}, "
              f"z−/z+ pick {_pct(x['lp'])}/{_pct(x['hp'])}" for x in g1["off_color"]]

    g2 = t["gate2"]
    L += ["", "## Gate 2 — Mid-Game Threat Branches (10–20 m)", "",
          f"IF the enemy team is heavy on a threat → buy from that branch. High-EQS reactive counters "
          f"(n{g2['n_good']} high-EQS games); EQS Δ = buyers − non-buyers in games where the enemy team is above the "
          f"hero-pool median on that axis (*all* = fallback to every game). ⏱ timing-critical, ⚡ simple active, "
          f"★ near-core = bought in ≥ {NEAR_CORE_PICK:.0%} of high-EQS games (plan for it, not an edge case).", ""]
    for bk, items in g2["branches"].items():
        L.append(f"### IF {bk.replace('_', ' ').upper()}")
        for x in items:
            tax = {"timing_critical_active": " ⏱", "simple_active": " ⚡"}.get(x["tax"], "")
            sc = ("" if x["gain_scope"] == "heavy" else f" ({x['gain_scope']})") + (
                " ⚠ neg EQS" if x["gain"] is not None and x["gain"] <= NEG_EQS else "")
            core = " ★ near-core" if x["pick"] >= NEAR_CORE_PICK else ""
            L.append(f"- **{x['item']}**{tax}{core} ({x['slot']} T{x['tier']}) — {x['med']:.1f}m"
                     f"{' (early answer)' if x['early'] else ''} · pick {x['pick']:.0%} (n{x['n']}) · "
                     f"EQS Δ {_num(x['gain'], 2, True)}{sc}")
            L.append(f"  - targets: {x['targets']}")
            if x["fallback"] != "-":
                L.append(f"  - passive/simple drop-in: {x['fallback']}")
            if x["ally"] != "-":
                L.append(f"  - {x['ally']}")
            if x["also"]:
                L.append(f"  - also answers: {', '.join(b.replace('_', ' ') for b in x['also'])}")
        L.append("")

    g3 = t["gate3"]
    L += ["## Gate 3 — Ahead vs Behind Pivot (20 m+)", "", "Game state at 15 m (±10% of match median net worth). "
          "Late first buys (≥ 20 m) by high-EQS players; Δ = pick vs the other state (★ = state-specific, ≥ +10 pp).", ""]
    for s in ("ahead", "behind"):
        x = g3["states"].get(s)
        if not x:
            continue
        if x["n"] < STATE_MIN_N:
            L.append(f"**IF {s.upper()}** (n{x['n']}): too few high-EQS games in this state — no read")
        else:
            L.append(f"**IF {s.upper()}** (n{x['n']}): " + (" → ".join(
                f"{'★ ' if r['specific'] else ''}{r['item']} {r['pick']:.0%} @{r['med']:.0f}m"
                + (f" ({r['delta_vs_other'] * 100:+.0f}pp)" if r["delta_vs_other"] is not None else "")
                for r in x["items"]) or "too few late buys")
                + ("" if x["compared"] else " *(other state too thin to compare)*"))
        L.append("")
    ps = g3.get("playstyle") or {}
    if ps:
        L.append(_table(["20 m+ playstyle (replays)", "ahead", "behind", "all high-EQS"],
                        [["isolation rate (>40 m)", *(_num(ps.get(s, {}).get("isolation_rate"), 2) for s in ("ahead", "behind", "all"))],
                         ["engage range m", *(_num(ps.get(s, {}).get("engage_range_m")) for s in ("ahead", "behind", "all"))],
                         ["fight entry delay s", *(_num(ps.get(s, {}).get("entry_delay_s")) for s in ("ahead", "behind", "all"))],
                         ["n", *(ps.get(s, {}).get("n", 0) for s in ("ahead", "behind", "all"))]]))
    zs = g3.get("zones") or {}
    if zs:
        zones = sorted({z for s in zs.values() for z in s})
        rows = []
        for z in zones:
            a, b = zs.get("ahead", {}).get(z), zs.get("behind", {}).get(z)
            if max((a or {}).get("n", 0), (b or {}).get("n", 0)) < ZONE_MIN_FIGHTS:
                continue
            cell = lambda r: (f"trade {r['trade']:.2f} · WTE {r['wte']:.0%} · died {r['died']:.0%} (n{r['n']})"  # noqa: E731
                              if r and r["n"] >= 5 else "-")
            rows.append([z, cell(a), cell(b)])
        if rows:
            L += ["", "Fight-zone trade skew, 20 m+ fights (high-EQS):", "",
                  _table(["zone", "ahead", "behind"], rows)]

    cb = t["combat"]
    L += ["", "## Combat & Pitfall Cheat Sheet", ""]
    bl = cb["baseline"]
    if bl:
        L.append("*[S2] verdicts vs the hero's own high-EQS baseline: " + " · ".join(
            f"{'1v1' if k == '1v1' else 'Group'} Eng {v['eng']:.0%}, trade {v['trade_eff']:.2f}" for k, v in bl.items()
            if v.get("trade_eff") is not None) + ". Full confidence = n ≥ 15 of the verdict's unit.*")
        L.append("")

    def fmt(x, verdict):
        tr = f"trade {x['trade']:.2f} ({x['delta']:+.2f})" if x["trade"] is not None else ""
        en = f"Eng {x['eng']:.0%} ({x['eng_delta'] * 100:+.0f}pp)" if x["eng"] is not None else ""
        wte = f"WTE {x['wte']:.0%}" if x["wte"] is not None else ""
        return (f"- **{x['enemy']}** {x['bucket']} {verdict} *{x['tag']}* — " + ", ".join(v for v in (tr, en, wte) if v)
                + f" (n {x['cn']} {x['basis']})")
    L.append("**ENGAGE**")
    more = lambda xs: ([f"- *+{len(xs) - CHEAT_TOP} more: " + ", ".join(f"{x['enemy']} {x['bucket']}" for x in xs[CHEAT_TOP:])  # noqa: E731
                        + "*"] if len(xs) > CHEAT_TOP else [])
    L += ([fmt(x, "ENGAGE") for x in cb["engage"][:CHEAT_TOP]] + more(cb["engage"])) or ["- none at full confidence"]
    L += ["", "**AVOID**"]
    L += ([fmt(x, "AVOID") for x in cb["avoid"][:CHEAT_TOP]] + more(cb["avoid"])) or ["- none at full confidence"]
    if cb["lowconf"]:
        L += ["", "*Leaning (low n, treat as CAREFUL):* " + "; ".join(
            f"{x['enemy']} {x['bucket']} leans {x['leans']}" for x in cb["lowconf"])]
    L += ["", "**Boon-7 (3.2k) flips**"]
    L += [f"- {f['enemy']}: {f['text']}" for f in cb["flips"]] or ["- none clear the floors (≥ 8 fights each side, |Δ| ≥ 0.08, colour change)"]
    L += ["", "**Cooldown-wait rules**"]
    L += [f"- {r['text']}" for r in cb["cooldown"]] or ["- none clear n ≥ 10 winning engages, lift ≥ 1.5×, z ≥ 2"]
    pf = t["pitfalls"]
    L += ["", f"**Pitfalls — why pros tank on {t['hero']}** (hero-wide, {pf['n_lo']} games z ≤ −0.5 vs {pf['n_hi']} z ≥ +0.5"
          + (f"; deaths from {pf['zones']['n_lo']} vs {pf['zones']['n_hi']} replays" if pf.get("zones") else "") + ")"]
    L += [f"{i + 1}. {b}" for i, b in enumerate(pf["bullets"])] or ["- no signal clears the floors"]
    z = (pf.get("zones") or {}).get("by_zone")
    if z:
        L += ["", "Deaths per game by zone (low-EQS vs high-EQS): " + " · ".join(
            f"{r['zone']} {r['lo_pg']:.1f} vs {r['hi_pg']:.1f}" for r in sorted(z, key=lambda r: -r["diff"]))]
    L.append("")
    return "\n".join(L)
