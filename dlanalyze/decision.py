"""Matchup decision map: similarity-weighted Eternus neighbourhood → counter items, alerts, playstyle, engage/avoid.

Sim = 0.5·cosine(enemy-lineup threat vectors) + 0.3·anchor overlap (lane + fed anchors; lineup overlap when no
anchors given) + 0.2·game-state match. Votes are weighted by Sim·EQS. Tier-2 (name-linked leaderboard, badge < 111)
rows are added only when Tier 1 has < min_matches rows with Sim ≥ 0.70 or the Tier-1 top-K mean Sim < 0.70.
Wins/losses are never used.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import polars as pl

from . import config as C
from . import farming as F
from . import gamedata as G
from . import io
from . import items_state as IS
from . import taxonomy as T

STATE_ORDER = {"behind": 0, "even": 1, "ahead": 2}
# Section 5 zone scopes (encounter midpoint, data/map_assets). no_walker_rift = the open-map bias check scope.
ZONE_SETS = {"open_map": ("open_map",), "objective": G.OBJECTIVE_ZONES,
             "no_walker_rift": ("open_map", "midboss", "base_patron")}
SPIKE_WINDOW_MIN = 2.0          # counters bought ≤ primary 4.8k minute + 2 m are judged against the spike
ACTIVE_CAP = 4
BASE_SLOTS = 9
ALLY_COMMON_PICK = 0.35         # an ally hero "commonly builds" an item at ≥ 35% of its Eternus games
ULT_SPLIT_MAX_T = 600           # pre-3.2k vs post-Boon-7 split looks at encounters before 10:00
ULT_FLIP_MIN_N = 8
CD_WAIT_MIN_N = 10              # winning pro-initiated engages needed for a cooldown-wait rule
CD_WAIT_MIN_LIFT = 1.5
CD_WAIT_MIN_Z = 2.0
CD_WAIT_MIN_WR_GAIN = 0.05      # … and engages after the cast must WIN more often than the other engages (fights
                                # cluster around enemy casts, so exposure alone over-credits any active ability)


@dataclass
class Query:
    hero: int
    enemies: list[int]
    lane: list[int] = field(default_factory=list)
    fed: dict[int, list[int]] = field(default_factory=dict)
    state: str = "even"
    noob_mode: bool = True
    k: int = 20
    min_matches: int = C.MIN_MATCHES_DEFAULT
    allies: list[int] = field(default_factory=list)
    ally_items: dict[int, list[int]] = field(default_factory=dict)
    zone: str = "all"                 # all | open_map | objective  (Section 5 [S2] encounters)
    pos: str | None = None            # core | utility | "1".."6"     (farm-priority rank at 15 m)


def _vec(d: dict) -> np.ndarray:
    return np.array([float(d.get(ax, 0.0)) for ax in C.THREAT_AXES])


def _cos(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return float(a @ b / (na * nb)) if na and nb else 0.0


def _wmedian(vals, w) -> float | None:
    if not len(vals):
        return None
    o = np.argsort(vals)
    v, ww = np.asarray(vals)[o], np.asarray(w)[o]
    c = np.cumsum(ww)
    return float(v[np.searchsorted(c, c[-1] / 2)])


class Engine:
    def __init__(self):
        self.eqs = pl.read_parquet(C.ANALYSIS / "player_eqs.parquet")
        self.tax = T.taxonomy()
        self.threat = T.hero_threats()
        self.names = io.hero_names()
        self.fb = (io.stage1_upgrade_buys().group_by("match_id", "account_id", "hero_id", "item_id")
                   .agg(t_buy=pl.col("t_buy").min()))
        self.buys = io.stage1_upgrade_buys()
        p = C.ANALYSIS / "enemy_threat_profiles.parquet"
        self.tele = pl.read_parquet(p) if p.exists() else None
        p = C.ANALYSIS / "encounters.parquet"
        self.enc = pl.read_parquet(p) if p.exists() else None
        p = C.ANALYSIS / "player_playstyle.parquet"
        self.play = pl.read_parquet(p) if p.exists() else None
        p = C.ANALYSIS / "buy_attributions.parquet"
        self.attr = pl.read_parquet(p) if p.exists() else None
        self.spend = IS.load()
        self.spikes = IS.load_spikes()
        self.meta = G.item_meta()
        self._core: list[dict] = []

    def hname(self, h) -> str:
        return self.names.get(int(h), str(h))

    def iname(self, i) -> str:
        return self.tax.get(int(i), {}).get("name") or io.item_name(i)

    # ── neighbourhood ────────────────────────────────────────────────────────────────────────────────────────
    def _query_vec(self, q: Query) -> np.ndarray:
        vs, ws = [], []
        for h in q.enemies:
            vs.append(_vec((self.threat.get(h) or {}).get("threat", {})))
            ws.append(2.0 if h in q.fed else 1.0)
        return np.average(vs, axis=0, weights=ws) if vs else np.zeros(len(C.THREAT_AXES))

    def _row_vecs(self, rows: pl.DataFrame) -> dict[tuple, np.ndarray]:
        """Enemy-lineup threat vector per row: telemetry profile of each enemy if the match has one, else baseline."""
        tele = {}
        if self.tele is not None:
            for r in self.tele.iter_rows(named=True):
                tele[(r["match_id"], r["team"])] = tele.get((r["match_id"], r["team"]), []) + [
                    _vec({ax: r[ax] for ax in C.THREAT_AXES})]
        base = {h: _vec(v.get("threat", {})) for h, v in self.threat.items()}
        out = {}
        for mid, aid, team, enemies in rows.select("match_id", "account_id", "team", "enemy_hero_ids").iter_rows():
            t = tele.get((mid, 1 - team))
            out[(mid, aid)] = (np.mean(t, axis=0) if t else
                               np.mean([base.get(h, np.zeros(len(C.THREAT_AXES))) for h in enemies], axis=0))
        return out

    def _fed_owned(self, rows: pl.DataFrame, q: Query) -> dict[tuple, float]:
        """Per row: mean over fed anchors of (0.5 if the fed hero is an enemy) + 0.5·share of fed items it owned by 20:00."""
        if not q.fed:
            return {}
        p = io.stage1_players().select("match_id", "account_id", "team", "hero_id")
        b = self.buys.filter(pl.col("t_buy") <= 1200)
        owned = b.group_by("match_id", "account_id").agg(pl.col("item_id").alias("own"))
        enemy_rows = (rows.select("match_id", "account_id", "team").join(
            p.rename({"account_id": "e_acct", "team": "e_team", "hero_id": "e_hero"}), on="match_id")
            .filter(pl.col("e_team") != pl.col("team")).filter(pl.col("e_hero").is_in(list(q.fed)))
            .join(owned.rename({"account_id": "e_acct"}), on=["match_id", "e_acct"], how="left"))
        score: dict[tuple, list] = {}
        for mid, aid, eh, own in enemy_rows.select("match_id", "account_id", "e_hero", "own").iter_rows():
            items = q.fed[eh]
            share = (sum(i in (own or []) for i in items) / len(items)) if items else 1.0
            score.setdefault((mid, aid), []).append(0.5 + 0.5 * share)
        return {k: sum(v) / len(q.fed) for k, v in score.items()}

    def neighbourhood(self, q: Query) -> tuple[pl.DataFrame, dict]:
        rows = self._pos_filter(self.eqs.filter((pl.col("hero_id") == q.hero) & pl.col("pool_tier").is_not_null()), q)
        if rows.is_empty():
            raise SystemExit(f"no pool rows for hero {self.hname(q.hero)}" + (f" at --pos {q.pos}" if q.pos else ""))
        qv = self._query_vec(q)
        rv = self._row_vecs(rows)
        fed = self._fed_owned(rows, q)
        qe, ql = set(q.enemies), set(q.lane)
        sims, cosv, anch, stm = [], [], [], []
        for r in rows.select("match_id", "account_id", "enemy_hero_ids", "lane_opp_hero_ids",
                             "game_state_10m").iter_rows(named=True):
            key = (r["match_id"], r["account_id"])
            c = max(0.0, _cos(qv, rv[key]))
            parts = []
            if ql:
                parts.append(len(ql & set(r["lane_opp_hero_ids"] or [])) / len(ql))
            if q.fed:
                parts.append(fed.get(key, 0.0))
            if not parts:
                parts.append(len(qe & set(r["enemy_hero_ids"] or [])) / max(len(qe), 1))
            a = sum(parts) / len(parts)
            gs = r["game_state_10m"] or "even"
            s = 1.0 if gs == q.state else (0.5 if abs(STATE_ORDER[gs] - STATE_ORDER[q.state]) == 1 else 0.0)
            cosv.append(c), anch.append(a), stm.append(s)
            sims.append(0.5 * c + 0.3 * a + 0.2 * s)
        rows = rows.with_columns(cos=pl.Series(cosv), anchor=pl.Series(anch), state_match=pl.Series(stm),
                                 sim=pl.Series(sims)).sort("sim", descending=True)
        t1 = rows.filter(pl.col("pool_tier") == "tier1_strict")
        hi = int((t1["sim"] >= C.HIGH_SIM).sum())
        top_mean = float(t1.head(q.k)["sim"].mean() or 0)
        fallback = hi < q.min_matches or top_mean < C.TIER2_SIM_FLOOR
        pool = rows if fallback else t1
        nb = pool.head(q.k).with_columns(w=pl.col("sim") * pl.col("eqs"))
        meta = {"hero": self.hname(q.hero), "pool_rows": rows.height, "tier1_rows": t1.height,
                "tier1_high_sim": hi, "tier1_topk_mean_sim": round(top_mean, 3), "tier2_fallback": fallback,
                "neighbourhood": nb.height, "nb_mean_sim": round(float(nb["sim"].mean()), 3),
                "nb_tier2": int((nb["pool_tier"] == "tier2_fallback").sum()),
                "nb_with_telemetry": int(nb["eqs_source"].eq("stage2").sum())}
        return nb, meta | {"_all": rows}

    @staticmethod
    def _pos_filter(rows: pl.DataFrame, q: Query) -> pl.DataFrame:
        if not q.pos or "pos_bucket" not in rows.columns:
            return rows
        if q.pos in ("core", "utility"):
            return rows.filter(pl.col("pos_bucket") == q.pos)
        return rows.filter(pl.col("team_nw_rank_15m") == int(q.pos))

    # ── sections ─────────────────────────────────────────────────────────────────────────────────────────────
    def receipts(self, nb: pl.DataFrame, q: Query) -> list[dict]:
        fb = self.fb.join(nb.select("match_id", "account_id"), on=["match_id", "account_id"])
        out = []
        for r in nb.iter_rows(named=True):
            mine = fb.filter((pl.col("match_id") == r["match_id"]) & (pl.col("account_id") == r["account_id"])
                             & pl.col("item_id").is_in([k for k, v in self.tax.items() if v["is_reactive_counter"]]))
            ctr = [f"{self.iname(i)} {int(t) // 60}m" for i, t in mine.sort("t_buy").select("item_id", "t_buy").head(3).iter_rows()]
            out.append({"match_id": r["match_id"], "pool": "T1" if r["pool_tier"] == "tier1_strict" else "T2",
                        "badge": r["player_badge"], "sim": round(r["sim"], 3), "eqs": round(r["eqs"], 3),
                        "eqs_source": r["eqs_source"], "state_10m": r["game_state_10m"],
                        "enemies": [self.hname(h) + ("*" if h in q.fed else "") for h in r["enemy_hero_ids"]],
                        "lane": [self.hname(h) for h in r["lane_opp_hero_ids"] or []], "counter_buys": ctr})
        return out

    def _pick_table(self, rows: pl.DataFrame, weight: str | None) -> pl.DataFrame:
        fb = self.fb.join(rows.select("match_id", "account_id", *( [weight] if weight else [])),
                          on=["match_id", "account_id"])
        tot = float(rows[weight].sum()) if weight else rows.height
        agg = fb.group_by("item_id").agg(
            pick=(pl.col(weight).sum() if weight else pl.len().cast(pl.Float64)) / tot,
            n=pl.len(), t=pl.col("t_buy"), **({"w": pl.col(weight)} if weight else {}))
        return agg

    def counter_items(self, nb: pl.DataFrame, allrows: pl.DataFrame, q: Query) -> tuple[list[dict], list[dict]]:
        base_rows = self._pos_filter(self.eqs.filter((pl.col("hero_id") == q.hero) & pl.col("pool_tier").is_not_null()), q)
        base = self._pick_table(base_rows, None).select("item_id", base_pick="pick", base_t="t")
        nbt = self._pick_table(nb, "w").join(base, on="item_id", how="left").with_columns(
            lift=pl.col("pick") / pl.col("base_pick").fill_null(0).clip(lower_bound=0.02))
        # core items for this hero and how much later the neighbourhood buys them
        core = []
        for r in nbt.filter(pl.col("base_pick") >= 0.4).iter_rows(named=True):
            bm = float(np.median(r["base_t"]))
            nm = _wmedian(r["t"], r["w"])
            core.append({"item_id": r["item_id"], "item": self.iname(r["item_id"]), "base_pick": round(r["base_pick"], 2),
                         "nb_pick": round(r["pick"], 2), "base_med_min": round(bm / 60, 1),
                         "nb_med_min": round(nm / 60, 1) if nm else None,
                         "delay_min": round((nm - bm) / 60, 1) if nm else None})
        delayed = sorted([c for c in core if c["delay_min"] is not None and c["delay_min"] >= 1.0],
                         key=lambda c: -c["delay_min"])
        self._core = core
        # EQS gain of buying item X inside the neighbourhood (sim-weighted), fallback to whole hero pool
        fb_nb = self.fb.join(nb.select("match_id", "account_id"), on=["match_id", "account_id"])
        fb_all = self.fb.join(allrows.select("match_id", "account_id"), on=["match_id", "account_id"])

        def gain(item: int, only: str | None = None) -> tuple[float | None, str]:
            for src, rows, fb in (("nb", nb, fb_nb), ("hero", allrows, fb_all)):
                if only and src != only:
                    continue
                ids = set(fb.filter(pl.col("item_id") == item).select("match_id", "account_id").iter_rows())
                m = rows.with_columns(b=pl.struct("match_id", "account_id").map_elements(
                    lambda s: (s["match_id"], s["account_id"]) in ids, return_dtype=pl.Boolean))
                yes, no = m.filter(pl.col("b")), m.filter(~pl.col("b"))
                if yes.height >= 3 and no.height >= 3:
                    wy, wn = yes["sim"].to_numpy(), no["sim"].to_numpy()
                    return float(np.average(yes["eqs"].to_numpy(), weights=wy) - np.average(no["eqs"].to_numpy(),
                                                                                              weights=wn)), src
            return None, "-"

        def med_buy(item: int, src: str) -> float | None:
            """Median first-buy minute of `item` in the same population the EQS gain used (nb: Sim·EQS-weighted)."""
            if src == "nb":
                x = fb_nb.filter(pl.col("item_id") == item).join(nb.select("match_id", "account_id", "w"),
                                                                 on=["match_id", "account_id"])
                v = _wmedian(x["t_buy"].to_numpy(), x["w"].to_numpy())
            else:
                x = fb_all.filter(pl.col("item_id") == item)["t_buy"]
                v = float(x.median()) if x.len() else None
            return v / 60 if v is not None else None

        qv_by_hero = {h: (self.threat.get(h) or {}).get("threat", {}) for h in q.enemies}
        # attributed targets: harness-agent buy attributions of this hero, neighbourhood first, else the hero pool
        # scope → item → {"n": buys, "p": {enemy: Σ probability}, "present": {enemy: buys where it was an enemy}}
        attr = {}
        if self.attr is not None and self.attr.height:
            for scope, rows in (("nb", nb), ("pool", allrows)):
                a = self.attr.join(rows.select("match_id", "account_id", "enemy_hero_ids"),
                                   on=["match_id", "account_id"])
                d = attr.setdefault(scope, {})
                for item, targets, enemies in a.select("item_id", "targets", "enemy_hero_ids").iter_rows():
                    e = d.setdefault(item, {"n": 0, "p": {}, "present": {}})
                    e["n"] += 1
                    for h in set(enemies or []) & set(q.enemies):
                        e["present"][h] = e["present"].get(h, 0) + 1
                    for t in targets or []:
                        if t["hero_id"] in q.enemies:
                            e["p"][t["hero_id"]] = e["p"].get(t["hero_id"], 0.0) + t["probability"]

        def attr_scores(e: dict) -> list[dict]:
            """Per queried enemy: mean probability over the attributed buys whose match had that enemy
            (mean(prob | enemy present)), not over all buys of the item; sorted by score."""
            sc = [{"hero": self.hname(h), "hero_id": h, "score": round(e["p"].get(h, 0.0) / npres, 3),
                   "n_present": npres, "n_attr": e["n"]} for h, npres in e["present"].items()]
            return sorted(sc, key=lambda x: (-x["score"], -x["n_present"]))

        def attr_ok(e: dict) -> list[dict]:
            """Targets that clear [attr]: item n ≥ ATTR_MIN_N, enemy present in ≥ ATTR_MIN_PRESENT of them and
            conditional mean ≥ ATTR_MIN_SCORE. Empty → the scope is thin."""
            if e["n"] < C.ATTR_MIN_N:
                return []
            return [x for x in attr_scores(e) if x["n_present"] >= C.ATTR_MIN_PRESENT and x["score"] >= C.ATTR_MIN_SCORE]
        out = []
        reactive = [k for k, v in self.tax.items() if v["is_reactive_counter"]]
        sel = nbt.filter((pl.col("lift") >= C.LIFT_MIN) & (pl.col("pick") >= 0.15) & (pl.col("n") >= 2)
                         & pl.col("item_id").is_in(list(self.tax))).with_columns(
            reactive=pl.col("item_id").is_in(reactive)).sort(["reactive", "lift"], descending=True)
        for r in sel.iter_rows(named=True):
            tx = self.tax[r["item_id"]]
            med = _wmedian(r["t"], r["w"])
            scored = []                                  # [prior]: taxonomy bucket × enemy threat (+0.2 if fed)
            for h, v in qv_by_hero.items():
                s_ = max([v.get(b, 0) for b in tx["counter_buckets"] if b in C.THREAT_AXES] or [0])
                scored.append((s_ + (0.2 if h in q.fed else 0.0), h))
            prior_targets = [f"{self.hname(h)} ({s_:.2f})" for s_, h in sorted(scored, reverse=True)[:2] if s_ >= 0.5]
            # neighbourhood first; fall back to the hero pool whenever the neighbourhood is thin (n < ATTR_MIN_N or
            # no queried enemy clears the conditional score), not only when it has no attributions at all
            scopes = [(sc, attr[sc][r["item_id"]]) for sc in ("nb", "pool") if r["item_id"] in attr.get(sc, {})]
            hit = next(((sc, e, ok) for sc, e in scopes if (ok := attr_ok(e))), None)
            if hit is None and scopes:                   # nothing clears: report the widest scope in --json
                sc, e = scopes[-1]
                hit = (sc, e, [])
            scope, tn, attr_targets, detail, top = None, 0, [], [], 0.0
            if hit:
                scope, e, ok = hit
                tn = e["n"]
                detail = attr_scores(e)
                shown = (ok or detail)[:3]
                attr_targets = [f"{x['hero']} ({x['score']:.2f}, {x['n_present']}/{tn})" for x in shown]
                top = ok[0]["score"] if ok else (detail[0]["score"] if detail else 0.0)
            # [attr n=X] replaces [prior] only when a scope clears attr_ok; thin ones stay in --json
            if hit and hit[2]:
                tsrc, targets, tlabel = "attributed", attr_targets, f"[attr n={tn}]"
            else:
                tsrc, targets, tlabel = "prior", prior_targets, "[prior]" if prior_targets else "-"
            # delayed core: the core item whose median is pushed back most among this item's buyers
            buyers = fb_nb.filter(pl.col("item_id") == r["item_id"]).select("match_id", "account_id")
            dc, dmax = None, 0.0
            for c in core:
                ts = fb_nb.join(buyers, on=["match_id", "account_id"]).filter(pl.col("item_id") == c["item_id"])["t_buy"]
                if ts.len() and float(ts.median()) / 60 - c["base_med_min"] > dmax and \
                        (med is None or c["base_med_min"] * 60 > med - 300):
                    dc, dmax = c["item"], float(ts.median()) / 60 - c["base_med_min"]
            g, gsrc = gain(r["item_id"])
            row = {"item_id": r["item_id"], "item": tx["name"], "slot": tx["slot_type"], "tier": tx["tier"],
                   "counters": tx["counter_buckets"], "reactive": tx["is_reactive_counter"],
                   "execution_tax": tx["execution_tax"], "nb_pick": round(r["pick"], 2),
                   "base_pick": round(r["base_pick"] or 0, 3), "lift": round(r["lift"], 2),
                   "median_min": round(med / 60, 1) if med else None, "delayed_core": dc,
                   "delay_min": round(dmax, 1) if dc else None, "targets": targets, "target_source": tsrc,
                   "attributed_n": tn, "attributed_scope": scope, "target_label": tlabel,
                   "prior_targets": prior_targets, "attributed_targets": attr_targets,
                   "attributed_top_score": round(top, 3), "attributed_target_detail": detail,
                   "eqs_gain": round(g, 3) if g is not None else None, "eqs_gain_src": gsrc, "substitutes": [],
                   "late_game_alts": [], "substitutes_rejected": []}
            if q.noob_mode and g is not None and g > 0:
                self._noob_substitutes(row, tx, g, gsrc, gain, med_buy)
            out.append(row)
        return out, delayed[:5]

    def _noob_substitutes(self, row: dict, tx: dict, g: float, gsrc: str, gain, med_buy) -> None:
        """Drop-in substitutes: same/lower tier, bought within ±5 min, strictly lower execution tax, ≥ 85% of the
        original's EQS gain on the same population. Higher-tier passives that answer the same threat are listed
        separately as late-game alternatives (their gain is measured on games that reached that timing)."""
        rank = C.EXEC_TAX_RANK
        if rank[tx["execution_tax"]] == 0:
            return
        buckets = set(tx["counter_buckets"]) - {"core_scaling_non_counter"}
        om = med_buy(row["item_id"], gsrc)
        row["median_buy_min_src"] = round(om, 1) if om is not None else None
        subs, late = [], []
        for k2, t2 in self.tax.items():
            if k2 == row["item_id"] or not set(t2["counter_buckets"]) & buckets:
                continue
            if rank[t2["execution_tax"]] >= rank[tx["execution_tax"]]:
                continue
            is_late = t2["tier"] > tx["tier"]
            if is_late and t2["execution_tax"] != "passive":
                continue
            g2, src2 = gain(k2, only=gsrc)               # same population as the original's gain
            if g2 is None or g2 < C.NOOB_GAIN_SHARE * g:
                continue
            sm = med_buy(k2, gsrc)
            info = {"item": t2["name"], "tier": t2["tier"], "execution_tax": t2["execution_tax"],
                    "median_buy_min": round(sm, 1) if sm is not None else None, "gain_share": round(g2 / g, 2),
                    "population": src2}
            if is_late:
                late.append((g2, info))
            elif sm is None or om is None or abs(sm - om) > C.NOOB_MAX_BUY_GAP_MIN:
                row["substitutes_rejected"].append(info | {"reason": f"buy timing {info['median_buy_min']}m vs "
                                                                      f"{round(om, 1) if om else None}m (> ±{C.NOOB_MAX_BUY_GAP_MIN:g} min)"})
            else:
                subs.append((g2, info))
        fmt = lambda i: f"{i['item']} (T{i['tier']}, {i['median_buy_min']}m, {i['gain_share'] * 100:.0f}% of gain, {i['population']})"
        row["substitutes"] = [fmt(i) for _, i in sorted(subs, key=lambda x: -x[0])[:3]]
        row["late_game_alts"] = [f"Late-game alt (T{i['tier']}): {i['item']} ({i['median_buy_min']}m vs "
                                 f"{row['median_buy_min_src']}m, {i['gain_share'] * 100:.0f}% of gain, {i['population']})"
                                 for _, i in sorted(late, key=lambda x: -x[0])[:C.NOOB_LATE_ALTS]]

    def unusual(self, nb: pl.DataFrame, q: Query) -> list[dict]:
        out = []
        if self.attr is not None and self.attr.height:
            a = self.attr.join(nb.select("match_id", "account_id", "sim"), on=["match_id", "account_id"]).filter(
                pl.col("is_unusual_for_hero"))
            for r in a.sort("sim", descending=True).head(6).iter_rows(named=True):
                tg = ", ".join(f"{t['hero_name']} {t['probability']:.1f} ({t['threat_bucket']})" for t in r["targets"])
                out.append({"source": f"agent:{r['model']}", "match_id": r["match_id"], "item": r["item_name"],
                            "minute": round(r["buy_time_s"] / 60, 1), "trigger": r["trigger_type"],
                            "why": tg or "no specific target", "note": r["playstyle_shift_note"],
                            "delayed_core": r["delayed_core_item_guess"]})
        base_rows = self.eqs.filter((pl.col("hero_id") == q.hero) & pl.col("pool_tier").is_not_null())
        base = self._pick_table(base_rows, None).select("item_id", base_pick="pick")
        fb = self.fb.join(nb.filter(pl.col("eqs") >= C.GOOD_EQS).select("match_id", "account_id"),
                          on=["match_id", "account_id"])
        cnt = fb.group_by("item_id").agg(n=pl.len(), t=pl.col("t_buy").median()).join(base, on="item_id")
        for r in cnt.filter((pl.col("base_pick") < C.UNUSUAL_PICK) & (pl.col("n") >= 2)
                            & pl.col("item_id").is_in(list(self.tax))).sort("n", descending=True).head(5).iter_rows(named=True):
            out.append({"source": "stats", "match_id": None, "item": self.iname(r["item_id"]),
                        "minute": round(r["t"] / 60, 1), "trigger": "unusual_pick",
                        "why": f"{r['n']}/{nb.height} similar high-EQS games vs {r['base_pick'] * 100:.0f}% hero base",
                        "note": "", "delayed_core": None})
        return out

    SPATIAL = ("isolation_rate", "engage_range_m", "entry_delay_s", "flank_angle_deg")

    def replay_neighbourhood(self, allrows: pl.DataFrame) -> tuple[pl.DataFrame, dict]:
        """Section 4 spatial metrics: top PLAY_REPLAY_K most similar *replayed* high-EQS rows of this hero (Sim ≥
        PLAY_REPLAY_MIN_SIM), Tier-1 only unless fewer than PLAY_REPLAY_MIN_T1 Tier-1 replays clear the floor, then
        Tier-2 replays join. Independent of the Stage-1+2 top-K, which rarely contains more than a few replays."""
        spatial = (self.play.filter((pl.col("phase") == "all") & pl.col("isolation_rate").is_not_null())
                   .select("match_id", "account_id").unique())
        cand = (allrows.filter((pl.col("eqs_source") == "stage2") & (pl.col("eqs") >= C.GOOD_EQS)
                               & (pl.col("sim") >= C.PLAY_REPLAY_MIN_SIM))
                .join(spatial, on=["match_id", "account_id"]).sort("sim", descending=True))
        t1 = cand.filter(pl.col("pool_tier") == "tier1_strict")
        fallback = t1.height < C.PLAY_REPLAY_MIN_T1
        rnb = (cand if fallback else t1).head(C.PLAY_REPLAY_K).with_columns(w=pl.col("sim") * pl.col("eqs"))
        meta = {"scope": "replayed high-EQS", "n": rnb.height, "k": C.PLAY_REPLAY_K, "min_sim": C.PLAY_REPLAY_MIN_SIM,
                "mean_sim": round(float(rnb["sim"].mean()), 3) if rnb.height else None,
                "tier1_candidates": t1.height, "candidates": cand.height, "tier2_fallback": fallback,
                "n_tier2": int((rnb["pool_tier"] == "tier2_fallback").sum())}
        return rnb, meta

    def playstyle(self, nb: pl.DataFrame, q: Query, allrows: pl.DataFrame | None = None) -> tuple[list[dict], dict]:
        if self.play is None:
            return [], {}
        allp = self.play.filter((pl.col("hero_id") == q.hero) & (pl.col("phase") == "all") & pl.col("pool_tier").is_not_null())
        nbp = allp.join(nb.select("match_id", "account_id", "w"), on=["match_id", "account_id"])
        rnb, rmeta = self.replay_neighbourhood(allrows) if allrows is not None else (nb, {"scope": "combined top-K"})
        rnbp = allp.join(rnb.select("match_id", "account_id", "w"), on=["match_id", "account_id"])
        rows = []
        metrics = [("spend15_weapon_ratio", "weapon share of 15m spend"), ("spend15_vitality_ratio", "vitality share"),
                   ("spend15_spirit_ratio", "spirit share"), ("isolation_rate", "isolation rate (>40 m)"),
                   ("engage_range_m", "engage range m"), ("entry_delay_s", "fight entry delay s"),
                   ("flank_angle_deg", "flank angle °"), ("first_maxed_t", "first ability maxed (s)")]
        for col, label in metrics:
            if col not in allp.columns:
                continue
            replay = col in self.SPATIAL
            a = (rnbp if replay else nbp).filter(pl.col(col).is_not_null())
            b = allp[col].drop_nulls()
            scope = "replay" if replay else "combined"
            if a.height < 3 or b.len() < 5:
                rows.append({"metric": label, "nb": None, "base": round(float(b.mean()), 2) if b.len() else None,
                             "delta": None, "n_nb": a.height, "scope": scope})
                continue
            nv = float(np.average(a[col].to_numpy(), weights=a["w"].to_numpy()))
            bv = float(b.mean())
            rows.append({"metric": label, "nb": round(nv, 2), "base": round(bv, 2), "delta": round(nv - bv, 2),
                         "n_nb": a.height, "scope": scope})
        fm_nb = nbp.filter(pl.col("first_maxed_ability").is_not_null())["first_maxed_ability"]
        fm_b = allp.filter(pl.col("first_maxed_ability").is_not_null())["first_maxed_ability"]
        if fm_nb.len() and fm_b.len():
            mn, mb = fm_nb.mode()[0], fm_b.mode()[0]
            rows.append({"metric": "first-maxed ability", "nb": f"{io.item_name(mn)} ({(fm_nb == mn).mean() * 100:.0f}%)",
                         "base": f"{io.item_name(mb)} ({(fm_b == mb).mean() * 100:.0f}%)",
                         "delta": "shift" if mn != mb else "same", "n_nb": fm_nb.len(), "scope": "combined"})
        return rows, rmeta

    # ── engage / avoid ───────────────────────────────────────────────────────────────────────────────────────
    def s2_encounters(self, q: Query, zone: str | None = None) -> pl.DataFrame | None:
        """ALL proximity encounter windows of the queried hero's high-EQS players (eqs ≥ GOOD_EQS), with numbers
        bucket. Eng% uses every window (walk-aways included); trade/WTE use every window where a fight occurred
        (pro- OR enemy-initiated), so ambushes and lost duels are not removed by first-hit selection.
        WTE (won the exchange) = survived the 10 s window AND (got the kill OR trade efficiency > 0.5)."""
        if self.enc is None or not self.enc.height or "fight_occurred" not in self.enc.columns:
            return None
        bucket = pl.lit(None, pl.String)
        for name, vals in reversed(list(C.S2_BUCKETS.items())):
            bucket = pl.when(pl.col("numbers").is_in(list(vals))).then(pl.lit(name)).otherwise(bucket)
        zone = zone or q.zone
        e = self.enc.filter(pl.col("hero_id") == q.hero)
        if "fight_zone" in e.columns and zone != "all":
            e = e.filter(pl.col("fight_zone").is_in(list(ZONE_SETS[zone])))
        eq = self._pos_filter(self.eqs, q).select("match_id", "account_id", "eqs")
        return (e.join(eq, on=["match_id", "account_id"])
                .filter(pl.col("eqs") >= C.GOOD_EQS)
                .with_columns(bucket=bucket,
                              fight=pl.col("fight_occurred") & pl.col("trade_eff_10s").is_not_null(),
                              won=~pl.col("died_10s") & (pl.col("kill_10s") | (pl.col("trade_eff_10s") > 0.5)))
                .filter(pl.col("bucket").is_not_null()))

    @staticmethod
    def _base(x: pl.DataFrame) -> dict:
        f = x.filter(pl.col("fight"))
        eng = float(x["engaged"].mean())
        te = f["trade_eff_10s"]
        return {"eng": round(eng, 3), "eng_sd": round(math.sqrt(max(eng * (1 - eng), 1e-6)), 3), "n_win": x.height,
                "trade_eff": round(float(te.mean()), 3) if f.height else None,
                "sd": round(float(te.std() or 0.0), 3) if f.height > 1 else None,
                "wte": round(float(f["won"].mean()), 3) if f.height else None, "n_fight": f.height,
                "players": x.select("match_id", "account_id").unique().height}

    @staticmethod
    def _dz(mean: float, n: int, mu: float, sd: float | None) -> tuple[float, float]:
        d = (mean - mu) / (sd or 1.0)
        return d, d * math.sqrt(n)

    def _trade_light(self, mean: float, n: int, base: dict) -> str:
        d, z = self._dz(mean, n, base["trade_eff"], base["sd"])
        return "GREEN" if d >= C.S2_D and z >= C.S2_Z else "RED" if d <= -C.S2_D and z <= -C.S2_Z else "AMBER"

    def _s2_judge(self, x: pl.DataFrame, base: dict) -> dict:
        """Combine Eng% (all windows) and unbiased trade (all fights), each vs the hero's high-EQS baseline in the
        same bucket. A test is 'significant' when |d| ≥ S2_D (baseline SDs) AND |z| ≥ S2_Z (standard errors).
          trade low                         → AVOID  "loses trades"
          Eng% low, trade high              → CAREFUL "selective" (pros pick their spots; good when they do)
          Eng% low otherwise                → AVOID  "walks away"
          trade high                        → ENGAGE "wins trades"
          Eng% high, trade known & not low  → ENGAGE "takes fights"
          else                              → CAREFUL"""
        f = x.filter(pl.col("fight"))
        eng = float(x["engaged"].mean())
        dE, zE = self._dz(eng, x.height, base["eng"], base["eng_sd"])
        eng_lo, eng_hi = dE <= -C.S2_D and zE <= -C.S2_Z, dE >= C.S2_D and zE >= C.S2_Z
        cell = {"n_win": x.height, "eng": round(eng, 2), "eng_delta": round(eng - base["eng"], 2), "eng_d": round(dE, 2),
                "eng_z": round(zE, 2), "n_fight": f.height, "trade_eff": None, "delta": None, "d": None, "z": None,
                "wte": None, "source": C.SRC_S2}
        tr_lo = tr_hi = False
        if f.height >= C.S2_MIN_N and base.get("trade_eff") is not None:
            m = float(f["trade_eff_10s"].mean())
            dT, zT = self._dz(m, f.height, base["trade_eff"], base["sd"])
            tr_lo, tr_hi = dT <= -C.S2_D and zT <= -C.S2_Z, dT >= C.S2_D and zT >= C.S2_Z
            cell |= {"trade_eff": round(m, 2), "delta": round(m - base["trade_eff"], 2), "d": round(dT, 2),
                     "z": round(zT, 2), "wte": round(float(f["won"].mean()), 2)}
        nf, nw = f.height, x.height
        if tr_lo:
            light, tag, cn, basis = "RED", "loses trades", nf, "fights"
        elif eng_lo:
            light, tag, cn, basis = (("AMBER", "selective", min(nw, nf), "windows+fights") if tr_hi
                                     else ("RED", "walks away", nw, "windows"))
        elif tr_hi:
            light, tag, cn, basis = "GREEN", "wins trades", nf, "fights"
        elif eng_hi and cell["trade_eff"] is not None:
            light, tag, cn, basis = "GREEN", "takes fights", nw, "windows"
        else:
            light, tag, cn, basis = "AMBER", "", nw, "windows"
        # confidence floor: ENGAGE/AVOID needs ≥ S2_CONF_N of its own unit, else it is shown as CAREFUL leaning X
        conf = "high" if cn >= C.S2_CONF_N else "low"
        leans = None
        if conf == "low" and light in ("RED", "GREEN"):
            leans, light = light, "AMBER"
        cell |= {"light": light, "tag": tag, "leans": leans, "confidence": conf, "confidence_n": cn,
                 "confidence_basis": basis,
                 "by_phase": {ph: {"n_win": y.height, "eng": round(float(y["engaged"].mean()), 2),
                                   "n_fight": int(y["fight"].sum()),
                                   "trade_eff": round(float(y.filter(pl.col("fight"))["trade_eff_10s"].mean()), 2)
                                   if y["fight"].any() else None}
                              for ph in [p_[2] for p_ in C.PHASES] if (y := x.filter(pl.col("phase") == ph)).height}}
        return cell

    def traffic_light(self, q: Query, allrows: pl.DataFrame) -> tuple[list[dict], dict]:
        """Per enemy: [S2] lights for 1v1 and Group (2v1_adv + teamfight) encounter windows from Eng% and unbiased
        trade, each calibrated against the hero's own high-EQS baseline in the same bucket (see _s2_judge), plus
        the [S1] overall EQS light (fallback when [S2] is thin).
        Item-spike flips need the sample floors (S2 ≥ FLIP_MIN_S2 fights, S1 ≥ FLIP_MIN_S1 matches, in BOTH
        buckets), |Δ| ≥ FLIP_MIN_DELTA and a colour change; everything else is listed in `flips_suppressed`."""
        def s1_color(v):
            return None if v is None else ("GREEN" if v >= 0.55 else "RED" if v <= 0.45 else "AMBER")

        e2 = self.s2_encounters(q)
        base = self._bucket_bases(e2)
        # open-map bias check: the same verdicts on (a) open_map windows only and (b) everything except Walker / Rift
        # windows, each against the hero's baseline in that same scope
        scopes = {}
        if e2 is not None and q.zone == "all" and "fight_zone" in e2.columns:
            for sc in ("open_map", "no_walker_rift"):
                es = self.s2_encounters(q, zone=sc)
                scopes[sc] = (es, self._bucket_bases(es))
        early = e2.filter(pl.col("t_sec") < ULT_SPLIT_MAX_T) if e2 is not None and e2.height else None
        base_early = self._base(early) if early is not None and early.height and early["fight"].sum() > 1 else None

        def s2_cell(x: pl.DataFrame, bk: str, b: dict | None = None) -> dict | None:
            b = base if b is None else b
            if not x.height:
                return None
            if bk not in b or x.height < C.S2_MIN_N:
                return {"n_win": x.height, "light": None, "source": C.SRC_S2}
            return self._s2_judge(x, b[bk])

        def suppressed(item, src, label, n_pre, n_post, why):
            return {"item": self.iname(item), "source": src, "n_pre": n_pre, "n_post": n_post, "reason": why,
                    "text": f"{self.iname(item)}{label}: suppressed ({why})"}

        def flip_or_suppress(item, src, label, metric, pre, post, floor, colour):
            n0, n1 = len(pre), len(post)
            if n0 < floor or n1 < floor:
                return None, suppressed(item, src, label, n0, n1, f"n {n0}/{n1} < {floor} per bucket")
            m0, m1 = float(np.mean(pre)), float(np.mean(post))
            c0, c1 = colour(m0, n0), colour(m1, n1)
            info = {"item": self.iname(item), "source": src, "metric": metric, "from": c0, "to": c1,
                    "pre": round(m0, 2), "post": round(m1, 2), "delta": round(m1 - m0, 2), "n_pre": n0, "n_post": n1}
            desc = f"{metric} {m0:.2f}→{m1:.2f}, Δ{m1 - m0:+.2f}, n {n0}/{n1}"
            if abs(m1 - m0) < C.FLIP_MIN_DELTA:
                return None, suppressed(item, src, label, n0, n1, f"{desc}; |Δ| < {C.FLIP_MIN_DELTA}")
            if c0 == c1:
                return None, suppressed(item, src, label, n0, n1, f"{desc}; stays {c0}")
            return info | {"is_flip": True, "text": f"{self.iname(item)}{label}: {c0}→{c1} ({desc})"}, None

        p = io.stage1_players().select("match_id", "account_id", "team", "hero_id")
        out = []
        for h in q.enemies:
            row = {"enemy": self.hname(h), "fed": h in q.fed, "1v1": None, "group": None, "overall": None,
                   "flips": [], "flips_suppressed": []}
            if e2 is not None:
                eh = e2.filter(pl.col("enemy_hero_id") == h)
                for bk in C.S2_BUCKETS:
                    row[bk] = s2_cell(eh.filter(pl.col("bucket") == bk), bk)
                for item in q.fed.get(h, []):
                    fights = eh.filter(pl.col("fight"))           # unbiased: pro- and enemy-initiated fights
                    has = fights.filter(pl.col("items_b").list.contains(item))["trade_eff_10s"].to_numpy()
                    no = fights.filter(~pl.col("items_b").list.contains(item))["trade_eff_10s"].to_numpy()
                    if not (len(has) or len(no)) or "s2_all" not in base:
                        continue
                    f, sup = flip_or_suppress(item, C.SRC_S2, "", "trade", no, has, C.FLIP_MIN_S2,
                                              lambda m, n: self._trade_light(m, n, base["s2_all"]))
                    (row["flips"].append(f) if f else row["flips_suppressed"].append(sup))
            w = allrows.filter(pl.col("enemy_hero_ids").list.contains(h))
            if w.height >= 5:
                v = float(w["eqs"].mean())
                row["overall"] = {"eqs_vs_enemy": round(v, 2), "n": w.height, "light": s1_color(v), "source": C.SRC_S1}
            # Stage-1 item-spike: my EQS when that enemy owned the item by 15:00 vs not
            for item in q.fed.get(h, []):
                enemy = (w.select("match_id", "team").join(p.filter(pl.col("hero_id") == h), on="match_id",
                                                           suffix="_e").filter(pl.col("team_e") != pl.col("team")))
                own = self.buys.filter((pl.col("item_id") == item) & (pl.col("t_buy") <= 900)).select(
                    "match_id", "account_id").unique()
                ids = set(enemy.join(own, on=["match_id", "account_id"])["match_id"].to_list())
                has = w.filter(pl.col("match_id").is_in(list(ids)))["eqs"].to_numpy()
                no = w.filter(~pl.col("match_id").is_in(list(ids)))["eqs"].to_numpy()
                if len(has) or len(no):
                    f, sup = flip_or_suppress(item, C.SRC_S1, " by 15m", "EQS", no, has, C.FLIP_MIN_S1,
                                              lambda m, n: s1_color(m))
                    (row["flips"].append(f) if f else row["flips_suppressed"].append(sup))
            if e2 is not None:
                eh = e2.filter(pl.col("enemy_hero_id") == h)
                row["zone_breakdown"], row["zone_flags"] = self._zone_breakdown(eh, h, row, scopes, s2_cell)
                if base_early is not None and "enemy_ult_unlocked" in eh.columns:
                    row["ult_split"], f, sup = self._ult_split(eh, base_early)
                    if f:
                        row["flips"].append(f)
                    elif sup:
                        row["flips_suppressed"].append(sup)
            has_s2 = any(row[bk] and row[bk].get("light") for bk in C.S2_BUCKETS)
            row["source"] = "S2 calibrated + S1 prior" if has_s2 else "S1 prior (S2 thin)"
            out.append(row)
        return out, base

    def _bucket_bases(self, e2: pl.DataFrame | None) -> dict:
        base = {}
        if e2 is not None and e2.height:
            for bk in C.S2_BUCKETS:
                x = e2.filter(pl.col("bucket") == bk)
                if x.height >= C.S2_MIN_N and x["fight"].sum() >= C.S2_MIN_N:
                    base[bk] = self._base(x)
            base["s2_all"] = self._base(e2)
        return base

    @staticmethod
    def _verdict(c: dict | None) -> str | None:
        return None if not c or c.get("light") is None else (c.get("leans") or c["light"])

    def _zone_breakdown(self, eh: pl.DataFrame, h: int, row: dict, scopes: dict, s2_cell) -> tuple[dict, list[str]]:
        """Per bucket: all-zone cell vs open_map-only and no-Walker/Rift cells (each vs its own scope baseline), plus
        the zone mix of this matchup's windows. A flag is raised when excluding Walker / Rift windows changes the
        verdict colour (counting a low-n lean as its leaning colour)."""
        out, flags = {}, []
        summ = lambda c: None if not c else {k: c.get(k) for k in ("light", "leans", "eng", "trade_eff", "n_win",
                                                                     "n_fight", "confidence")}
        if "fight_zone" in eh.columns and eh.height:
            zc = eh["fight_zone"].value_counts()
            out["zone_share"] = {z: round(n / eh.height, 3) for z, n in zc.iter_rows()}
        for bk in C.S2_BUCKETS:
            cell = {"all": summ(row.get(bk))}
            for sc, (es, b) in scopes.items():
                x = es.filter((pl.col("enemy_hero_id") == h) & (pl.col("bucket") == bk)) if es is not None else None
                cell[sc] = summ(s2_cell(x, bk, b)) if x is not None else None
            out[bk] = cell
            va, vx = self._verdict(cell["all"]), self._verdict(cell.get("no_walker_rift"))
            if va and vx and va != vx:
                lab = {"GREEN": "ENGAGE", "AMBER": "CAREFUL", "RED": "AVOID"}
                low = " (low n)" if "low" in ((cell["all"] or {}).get("confidence"),
                                              (cell.get("no_walker_rift") or {}).get("confidence")) else ""
                flags.append(f"{bk}: ⚠ walker-inflated (open-map {lab[vx]}){low}" if va == "GREEN"
                             else f"{bk}: open-map {lab[vx]} (vs {lab[va]} with Walker/Rift fights){low}")
        return out, flags

    def _ult_split(self, eh: pl.DataFrame, base_early: dict) -> tuple[dict, dict | None, dict | None]:
        """Encounters before 10:00 split by whether the enemy had reached 3,200 souls (Boon 7, ultimate unlocked)."""
        x = eh.filter(pl.col("t_sec") < ULT_SPLIT_MAX_T)
        info = {}
        arrs = {}
        for name, sub in (("pre_3200", x.filter(~pl.col("enemy_ult_unlocked"))),
                          ("post_ult", x.filter(pl.col("enemy_ult_unlocked")))):
            f = sub.filter(pl.col("fight"))
            arrs[name] = f["trade_eff_10s"].to_numpy()
            info[name] = {"n_win": sub.height, "eng": round(float(sub["engaged"].mean()), 3) if sub.height else None,
                          "n_fight": f.height, "trade_eff": round(float(f["trade_eff_10s"].mean()), 3) if f.height else None}
        n0, n1 = len(arrs["pre_3200"]), len(arrs["post_ult"])
        lab = {"GREEN": "ENGAGE", "AMBER": "CAREFUL", "RED": "AVOID"}
        if n0 < ULT_FLIP_MIN_N or n1 < ULT_FLIP_MIN_N:
            return info, None, ({"source": C.SRC_S2, "kind": "ult_unlock", "n_pre": n0, "n_post": n1,
                                 "text": f"pre-3.2k → post-ult: suppressed (n {n0}/{n1} < {ULT_FLIP_MIN_N} fights)"}
                                if n0 + n1 else None)
        m0, m1 = float(np.mean(arrs["pre_3200"])), float(np.mean(arrs["post_ult"]))
        c0, c1 = self._trade_light(m0, n0, base_early), self._trade_light(m1, n1, base_early)
        e0, e1 = info["pre_3200"]["eng"], info["post_ult"]["eng"]
        desc = (f"trade {m0:.2f}→{m1:.2f}, Δ{m1 - m0:+.2f}, Eng {e0:.0%}→{e1:.0%}, n {n0}/{n1}, <10:00")
        base = {"source": C.SRC_S2, "kind": "ult_unlock", "metric": "trade", "from": c0, "to": c1, "pre": round(m0, 2),
                "post": round(m1, 2), "delta": round(m1 - m0, 2), "n_pre": n0, "n_post": n1}
        if abs(m1 - m0) < C.FLIP_MIN_DELTA or c0 == c1:
            why = f"|Δ| < {C.FLIP_MIN_DELTA}" if abs(m1 - m0) < C.FLIP_MIN_DELTA else f"stays {c0}"
            return info, None, base | {"text": f"pre-3.2k → post-ult: suppressed ({desc}; {why})"}
        return info, base | {"is_flip": True, "text": f"pre-3.2k {lab[c0]} → post-ult {lab[c1]} ({desc})"}, None

    # ── cooldown-wait rules ──────────────────────────────────────────────────────────────────────────────────
    def cooldown_wait(self, e2: pl.DataFrame | None, enemies: list[int], min_n: int = CD_WAIT_MIN_N) -> tuple[list, list]:
        """Per (enemy, key ability): among the high-EQS pros' WINNING pro-initiated fights vs that enemy, the share
        that started ≤ 30 s after the enemy spent the ability, vs the exposure rate (share of ALL proximity windows
        vs that enemy with the ability spent in the prior 30 s). Ultimates only count windows where the enemy had
        reached 3,200 souls. A rule needs ≥ min_n winning engages, lift ≥ CD_WAIT_MIN_LIFT, z ≥ CD_WAIT_MIN_Z and a
        post-cast engage win rate ≥ CD_WAIT_MIN_WR_GAIN above the win rate of the other engages (control for fights
        simply clustering around enemy casts)."""
        rules, weak = [], []
        if e2 is None or not e2.height or "enemy_key_ids_30s" not in e2.columns:
            return rules, weak
        keys = G.key_abilities()
        for h in enemies:
            eh = e2.filter(pl.col("enemy_hero_id") == h)
            for ab, meta in keys.get(h, {}).items():
                sc = eh.filter(pl.col("enemy_ult_unlocked")) if meta["kind"] == "ultimate" else eh
                if not sc.height:
                    continue
                post = pl.col("enemy_key_ids_30s").list.contains(ab).fill_null(False)
                sc = sc.with_columns(post=post)
                expo = float(sc["post"].mean())
                eng = sc.filter(pl.col("fight") & (pl.col("initiator") == "a"))
                wins = eng.filter(pl.col("won"))
                nw, k = wins.height, int(wins["post"].sum())
                share = k / nw if nw else 0.0
                se = math.sqrt(max(expo * (1 - expo), 1e-9) / max(nw, 1))
                z, lift = (share - expo) / se, (share / expo if expo > 0 else None)
                pw = wins.filter("post")
                secs = (pw.select("enemy_key_ids_30s", "enemy_key_secs_30s").explode(["enemy_key_ids_30s", "enemy_key_secs_30s"])
                        .filter(pl.col("enemy_key_ids_30s") == ab)["enemy_key_secs_30s"]) if pw.height else pl.Series([])
                te = lambda d: round(float(d["trade_eff_10s"].mean()), 3) if d.height else None
                ep, eo = eng.filter("post"), eng.filter(~pl.col("post"))
                wr_p = float(ep["won"].mean()) if ep.height else None
                wr_o = float(eo["won"].mean()) if eo.height else None
                r = {"enemy": self.hname(h), "enemy_hero_id": h, "ability": meta.get("name") or io.item_name(ab),
                     "ability_id": ab, "kind": meta["kind"], "winning_engages": nw, "post_cast": k,
                     "share_post_cast": round(share, 3), "exposure": round(expo, 3),
                     "lift": round(lift, 2) if lift else None, "z": round(z, 2),
                     "median_secs_post_cast": round(float(secs.median()), 1) if secs.len() else None,
                     "trade_post_cast_engages": te(ep), "trade_other_engages": te(eo),
                     "win_rate_post_cast": round(wr_p, 3) if wr_p is not None else None,
                     "win_rate_other": round(wr_o, 3) if wr_o is not None else None,
                     "engages_post_cast": ep.height, "source": C.SRC_S2}
                if (nw >= min_n and lift and lift >= CD_WAIT_MIN_LIFT and z >= CD_WAIT_MIN_Z and k >= 3
                        and wr_p is not None and wr_o is not None and wr_p >= wr_o + CD_WAIT_MIN_WR_GAIN):
                    r["text"] = (f"Wait out {r['enemy']} {r['ability']} ({share:.0%} of winning engages start ≤30 s "
                                 f"after it is spent, median {r['median_secs_post_cast']:.0f} s, vs {expo:.0%} of all "
                                 f"windows; engage win rate {wr_p:.0%} post-cast vs {wr_o:.0%} otherwise; n={nw})")
                    rules.append(r)
                elif k:
                    weak.append(r)
        return sorted(rules, key=lambda r: -r["z"]), sorted(weak, key=lambda r: -r["z"])[:8]

    # ── shop guardrails (Section 2) ──────────────────────────────────────────────────────────────────────────
    def _primary_spike(self, rows: pl.DataFrame, weight: str | None) -> dict | None:
        if self.spikes is None:
            return None
        x = self.spikes.filter(pl.col("source") == "stage1").join(
            rows.select("match_id", "account_id", *([weight] if weight else [])), on=["match_id", "account_id"])
        y = x.filter(pl.col("primary_spike_cat").is_not_null())
        if y.height < 5:
            return None
        w = y[weight].to_numpy() if weight else np.ones(y.height)
        cats = y["primary_spike_cat"].to_list()
        tot = {c: float(w[[i for i, cc in enumerate(cats) if cc == c]].sum()) for c in set(cats)}
        cat = max(tot, key=tot.get)
        sel = y.with_columns(w_=pl.Series(w)).filter(pl.col("primary_spike_cat") == cat)
        med = _wmedian(sel["primary_spike_s"].to_numpy(), sel["w_"].to_numpy())
        return {"category": cat, "median_min": round(med / 60, 1), "share": round(tot[cat] / sum(tot.values()), 2),
                "n": y.height, "never_crossed": x.height - y.height}

    def _first_flex_min(self) -> float | None:
        """Median per-team time of the first sustained 10th-slot buy (≥ 10 items held and still ≥ 10 at the next buy):
        an upper-bound proxy for the first destroyed enemy Walker (= first Flex slot)."""
        if self.spend is None:
            return None
        sp = (self.spend.filter(pl.col("source") == "stage1").sort("match_id", "account_id", "t_sec")
              .with_columns(nxt=pl.col("occupied_slots").shift(-1).over("match_id", "account_id")))
        f = sp.filter((pl.col("occupied_slots") >= 10) & (pl.col("nxt").fill_null(10) >= 10)).group_by(
            "match_id", "team").agg(t=pl.col("t_sec").min())
        return round(float(f["t"].median()) / 60, 1) if f.height else None

    def shop_guardrails(self, nb: pl.DataFrame, allrows: pl.DataFrame, q: Query, items: list[dict]) -> dict:
        prim, scope = self._primary_spike(nb, "w"), "neighbourhood"
        if prim is None:
            prim, scope = self._primary_spike(allrows, None), "hero pool"
        out = {"primary_4800": (prim | {"scope": scope}) if prim else None, "warnings": [], "spike_jump": G.spike_jump()}
        for r in items:
            r["is_active"] = bool(self.meta.get(r["item_id"], {}).get("is_active"))
            r["spike_flag"] = None
            if prim and r["median_min"] is not None and r["median_min"] <= prim["median_min"] + SPIKE_WINDOW_MIN:
                r["spike_flag"] = "helps_4.8k" if r["slot"] == prim["category"] else "off_color_pre_4.8k"
        # 4-active cap: hero core spine (base pick ≥ 40%) + the counters in display order
        core_act = [c["item"] for c in self._core if self.meta.get(c["item_id"], {}).get("is_active")]
        core_ids = {c["item_id"] for c in self._core}
        cum = len(core_act)
        out["core_actives"] = core_act
        for r in items[:12]:
            if r["is_active"] and r["item_id"] not in core_ids:
                cum += 1
            r["actives_cum"] = cum
            r["active_cap_flag"] = bool(r["is_active"] and r["item_id"] not in core_ids and cum > ACTIVE_CAP)
        over = [r["item"] for r in items[:12] if r["active_cap_flag"]]
        if over:
            out["warnings"].append(f"4-active cap: core spine already has {len(core_act)} active(s) "
                                   f"({', '.join(core_act) or '-'}); {', '.join(over)} would be active #{ACTIVE_CAP + 1}+ "
                                   f"→ swap an active, or take a passive alternative")
        # slot pressure before the first Flex slot: expected items held at that time if you follow the core spine
        # (base pick ≥ 40%, bought by then) + the reactive counters bought by then, each weighted by how often the
        # hero pool still holds it at that time once bought (T1 fillers are mostly sold)
        flex = self._first_flex_min()
        out["first_flex_min"] = flex
        if flex:
            ft = flex * 60
            hb = (self.buys.join(allrows.select("match_id", "account_id"), on=["match_id", "account_id"])
                  .filter(pl.col("t_buy") <= ft).group_by("item_id")
                  .agg(hold=(pl.col("t_gone").is_null() | (pl.col("t_gone") > ft)).mean()))
            hold = dict(hb.iter_rows())
            spine = [(c["item"], hold.get(c["item_id"], 1.0)) for c in self._core if c["base_med_min"] <= flex]
            extra = [(r["item"], hold.get(r["item_id"], 1.0)) for r in items[:12] if r["reactive"]
                     and r["item_id"] not in core_ids and r["median_min"] is not None and r["median_min"] <= flex]
            exp_ = sum(p_ for _, p_ in spine + extra)
            out["slot_pressure"] = {"first_flex_min": flex, "core_spine_by_flex": [n for n, _ in spine],
                                    "reactive_counters_by_flex": [n for n, _ in extra],
                                    "expected_held": round(exp_, 1), "base_slots": BASE_SLOTS,
                                    "hold_prob": {n: round(p_, 2) for n, p_ in spine + extra}}
            if exp_ > BASE_SLOTS:
                out["warnings"].append(
                    f"slot pressure: core spine ({len(spine)}) + reactive counters ({len(extra)}: "
                    f"{', '.join(n for n, _ in extra) or '-'}) bought before ~{flex} min (first 10th-slot buy, Flex "
                    f"proxy) → ≈{exp_:.1f} items still held then > {BASE_SLOTS} base slots; plan which early item to sell")
        return out

    # ── ally counter redundancy ──────────────────────────────────────────────────────────────────────────────
    def ally_redundancy(self, q: Query, items: list[dict]) -> list[str]:
        if not (q.allies or q.ally_items):
            return []
        pool = self.eqs.filter(pl.col("pool_tier").is_not_null()).select("match_id", "account_id", "hero_id")
        n_h = dict(pool.group_by("hero_id").len().iter_rows())
        picks = (self.fb.join(pool.select("match_id", "account_id"), on=["match_id", "account_id"])
                 .group_by("hero_id", "item_id").len())
        pick = {(h, i): c / n_h[h] for h, i, c in picks.iter_rows() if n_h.get(h)}
        fam_of = lambda tx: tx.get("team_redundancy") or ("shared_utility" if tx["is_reactive_counter"]
                                                          and tx["counter_buckets"] == ["sustain_heal"] else None)
        warns = []
        for r in items:
            r["ally_redundancy"] = []
            tx = self.tax.get(r["item_id"], {})
            fam = fam_of(tx) if tx else None
            if not fam:
                continue
            same = [k for k, v in self.tax.items() if fam_of(v) == fam]
            for ally, its in q.ally_items.items():
                for i in its:
                    if i in same:
                        r["ally_redundancy"].append(f"{self.hname(ally)} owns {self.iname(i)} ({fam})")
            for ally in q.allies:
                best = max(((pick.get((ally, i), 0.0), i) for i in same), default=(0.0, None))
                if best[1] is not None and best[0] >= ALLY_COMMON_PICK and not any(
                        self.hname(ally) in x for x in r["ally_redundancy"]):
                    r["ally_redundancy"].append(f"{self.hname(ally)} builds {self.iname(best[1])} in "
                                                f"{best[0]:.0%} of Eternus games ({fam})")
            if r["ally_redundancy"]:
                warns.append(f"{r['item']}: " + "; ".join(r["ally_redundancy"]) + (
                    " → diminishing stack, skip unless you are the main carrier" if fam == "diminishing"
                    else " → one team copy covers it, spend the slot elsewhere"))
        return warns

    # ── Pos 1–6 readout (Section 4) ──────────────────────────────────────────────────────────────────────────
    def pos_readout(self, nb: pl.DataFrame, q: Query) -> dict:
        base = self.eqs.filter((pl.col("hero_id") == q.hero) & pl.col("pool_tier").is_not_null()
                               & pl.col("team_nw_rank_15m").is_not_null())
        def dist(rows, w=None):
            rows = rows.filter(pl.col("team_nw_rank_15m").is_not_null())
            if not rows.height:
                return None
            ww = rows[w].to_numpy() if w else np.ones(rows.height)
            rk = rows["team_nw_rank_15m"].to_numpy()
            tot = ww.sum()
            by = {str(k): round(float(ww[rk == k].sum() / tot), 3) for k in range(1, 7)}
            return {"core": round(float(ww[rk <= 3].sum() / tot), 3), "utility": round(float(ww[rk >= 4].sum() / tot), 3),
                    "by_pos": by, "n": rows.height}
        return {"neighbourhood": dist(nb, "w"), "hero_base": dist(base), "filter": q.pos}

    def run(self, q: Query) -> dict:
        nb, meta = self.neighbourhood(q)
        allrows = meta.pop("_all")
        items, delayed = self.counter_items(nb, allrows, q)
        guard = self.shop_guardrails(nb, allrows, q, items)
        guard["ally_warnings"] = self.ally_redundancy(q, items)
        ea, ea_base = self.traffic_light(q, allrows)
        play, play_meta = self.playstyle(nb, q, allrows)
        cd_rules, cd_weak = self.cooldown_wait(self.s2_encounters(q), q.enemies)
        farm = F.hero_summary(q.hero, q.pos if q.pos in ("core", "utility") else "all")
        from . import diagnose as D                      # local import: diagnose uses Engine lazily
        fail = D.failure_modes(self, q, allrows)
        return {"query": {"hero": self.hname(q.hero), "enemies": [self.hname(h) for h in q.enemies],
                          "lane": [self.hname(h) for h in q.lane],
                          "fed": {self.hname(h): [self.iname(i) for i in v] for h, v in q.fed.items()},
                          "state": q.state, "noob_mode": q.noob_mode, "k": q.k,
                          "allies": [self.hname(h) for h in q.allies],
                          "ally_items": {self.hname(h): [self.iname(i) for i in v] for h, v in q.ally_items.items()},
                          "zone": q.zone, "pos": q.pos},
                "meta": meta, "receipts": self.receipts(nb, q), "counter_items": items, "delayed_core": delayed,
                "shop_guardrails": guard,
                "unusual": self.unusual(nb, q), "playstyle": play, "playstyle_replay_nb": play_meta,
                "pos_readout": self.pos_readout(nb, q), "farming": farm,
                "engage_avoid": ea, "engage_baseline": ea_base, "failure_modes": fail,
                "cooldown_wait": {"rules": cd_rules, "candidates_below_threshold": cd_weak,
                                  "criteria": {"min_winning_engages": CD_WAIT_MIN_N, "min_lift": CD_WAIT_MIN_LIFT,
                                               "min_z": CD_WAIT_MIN_Z, "min_win_rate_gain": CD_WAIT_MIN_WR_GAIN,
                                               "window_s": 30}}}
