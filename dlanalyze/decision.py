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
from . import io
from . import taxonomy as T

STATE_ORDER = {"behind": 0, "even": 1, "ahead": 2}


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
        rows = self.eqs.filter((pl.col("hero_id") == q.hero) & pl.col("pool_tier").is_not_null())
        if rows.is_empty():
            raise SystemExit(f"no pool rows for hero {self.hname(q.hero)}")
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
        base_rows = self.eqs.filter((pl.col("hero_id") == q.hero) & pl.col("pool_tier").is_not_null())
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
        attr_targets = {}
        if self.attr is not None and self.attr.height:
            a = self.attr.join(nb.select("match_id", "account_id"), on=["match_id", "account_id"])
            for item, targets in a.select("item_id", "targets").iter_rows():
                for t in targets or []:
                    if t["hero_id"] in q.enemies:
                        attr_targets.setdefault(item, {}).setdefault(t["hero_id"], 0.0)
                        attr_targets[item][t["hero_id"]] += t["probability"]
        out = []
        reactive = [k for k, v in self.tax.items() if v["is_reactive_counter"]]
        sel = nbt.filter((pl.col("lift") >= C.LIFT_MIN) & (pl.col("pick") >= 0.15) & (pl.col("n") >= 2)
                         & pl.col("item_id").is_in(list(self.tax))).with_columns(
            reactive=pl.col("item_id").is_in(reactive)).sort(["reactive", "lift"], descending=True)
        for r in sel.iter_rows(named=True):
            tx = self.tax[r["item_id"]]
            med = _wmedian(r["t"], r["w"])
            if r["item_id"] in attr_targets:
                tg = sorted(attr_targets[r["item_id"]].items(), key=lambda kv: -kv[1])[:3]
                targets = [f"{self.hname(h)} (agent {p:.1f})" for h, p in tg]
            else:
                scored = []
                for h, v in qv_by_hero.items():
                    s = max([v.get(b, 0) for b in tx["counter_buckets"] if b in C.THREAT_AXES] or [0])
                    if h in q.fed:
                        s += 0.2
                    scored.append((s, h))
                targets = [f"{self.hname(h)} ({s:.2f})" for s, h in sorted(scored, reverse=True)[:2] if s >= 0.5]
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
                   "delay_min": round(dmax, 1) if dc else None, "targets": targets,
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

    def playstyle(self, nb: pl.DataFrame, q: Query) -> list[dict]:
        if self.play is None:
            return []
        allp = self.play.filter((pl.col("hero_id") == q.hero) & (pl.col("phase") == "all") & pl.col("pool_tier").is_not_null())
        nbp = allp.join(nb.select("match_id", "account_id", "w"), on=["match_id", "account_id"])
        rows = []
        metrics = [("spend15_weapon_ratio", "weapon share of 15m spend"), ("spend15_vitality_ratio", "vitality share"),
                   ("spend15_spirit_ratio", "spirit share"), ("isolation_rate", "isolation rate (>40 m)"),
                   ("engage_range_m", "engage range m"), ("entry_delay_s", "fight entry delay s"),
                   ("flank_angle_deg", "flank angle °"), ("first_maxed_t", "first ability maxed (s)")]
        for col, label in metrics:
            if col not in allp.columns:
                continue
            a = nbp.filter(pl.col(col).is_not_null())
            b = allp[col].drop_nulls()
            if a.height < 3 or b.len() < 5:
                rows.append({"metric": label, "nb": None, "base": round(float(b.mean()), 2) if b.len() else None,
                             "delta": None, "n_nb": a.height})
                continue
            nv = float(np.average(a[col].to_numpy(), weights=a["w"].to_numpy()))
            bv = float(b.mean())
            rows.append({"metric": label, "nb": round(nv, 2), "base": round(bv, 2), "delta": round(nv - bv, 2),
                         "n_nb": a.height})
        fm_nb = nbp.filter(pl.col("first_maxed_ability").is_not_null())["first_maxed_ability"]
        fm_b = allp.filter(pl.col("first_maxed_ability").is_not_null())["first_maxed_ability"]
        if fm_nb.len() and fm_b.len():
            mn, mb = fm_nb.mode()[0], fm_b.mode()[0]
            rows.append({"metric": "first-maxed ability", "nb": f"{io.item_name(mn)} ({(fm_nb == mn).mean() * 100:.0f}%)",
                         "base": f"{io.item_name(mb)} ({(fm_b == mb).mean() * 100:.0f}%)",
                         "delta": "shift" if mn != mb else "same", "n_nb": fm_nb.len()})
        return rows

    def traffic_light(self, q: Query, allrows: pl.DataFrame) -> list[dict]:
        """Per enemy: phase lights from replay encounters ([S2], stage2_telemetry) and an overall light from the
        hero pool's EQS ([S1], stage1_estimate). Item-spike flips are emitted only above the sample floors
        (S2: ≥ FLIP_MIN_S2 engaged encounters in BOTH the pre- and post-item buckets; S1: ≥ FLIP_MIN_S1 matches in
        the enemy-owns-item bucket and its complement); comparisons under the floor go to `flips_suppressed`."""
        out = []

        def color(v):
            return None if v is None else ("GREEN" if v >= 0.55 else "RED" if v <= 0.45 else "AMBER")

        def flip(item, src, metric, pre, post, label):
            c0, c1 = color(float(pre.mean())), color(float(post.mean()))
            return {"item": self.iname(item), "source": src, "metric": metric, "from": c0, "to": c1,
                    "is_flip": c0 != c1, "pre": round(float(pre.mean()), 2), "post": round(float(post.mean()), 2),
                    "n_pre": pre.len(), "n_post": post.len(),
                    "text": f"{self.iname(item)}{label}: {c0}→{c1} ({metric} {pre.mean():.2f}→{post.mean():.2f}, "
                            f"n {pre.len()}/{post.len()})" + ("  FLIP" if c0 != c1 else ", no flip")}

        def suppressed(item, src, label, n_pre, n_post, floor):
            return {"item": self.iname(item), "source": src, "n_pre": n_pre, "n_post": n_post, "floor": floor,
                    "text": f"{self.iname(item)}{label}: n {n_pre}/{n_post} < {floor} per bucket, suppressed"}

        p = io.stage1_players().select("match_id", "account_id", "team", "hero_id")
        for h in q.enemies:
            row = {"enemy": self.hname(h), "fed": h in q.fed, "phases": {}, "flips": [], "flips_suppressed": []}
            if self.enc is not None and self.enc.height:
                e = self.enc.filter((pl.col("hero_id") == q.hero) & (pl.col("enemy_hero_id") == h) & pl.col("engaged"))
                for ph in [p_[2] for p_ in C.PHASES]:
                    x = e.filter(pl.col("phase") == ph)["trade_eff_10s"].drop_nulls()
                    if x.len() >= 5:
                        row["phases"][ph] = {"trade_eff": round(float(x.mean()), 2), "n": x.len(),
                                             "light": color(float(x.mean())), "source": C.SRC_S2}
                for item in q.fed.get(h, []):
                    has = e.filter(pl.col("items_b").list.contains(item))["trade_eff_10s"].drop_nulls()
                    no = e.filter(~pl.col("items_b").list.contains(item))["trade_eff_10s"].drop_nulls()
                    if not (has.len() or no.len()):
                        continue
                    if has.len() >= C.FLIP_MIN_S2 and no.len() >= C.FLIP_MIN_S2:
                        f = flip(item, C.SRC_S2, "trade", no, has, "")
                        if f["is_flip"]:
                            row["flips"].append(f)
                    else:
                        row["flips_suppressed"].append(suppressed(item, C.SRC_S2, "", no.len(), has.len(), C.FLIP_MIN_S2))
            src = "telemetry + stage1 prior" if row["phases"] else "stage1 prior"
            w = allrows.filter(pl.col("enemy_hero_ids").list.contains(h))
            if w.height >= 5:
                v = float(w["eqs"].mean())
                row["phases"]["all"] = {"eqs_vs_enemy": round(v, 2), "n": w.height, "light": color(v),
                                        "source": C.SRC_S1}
            # Stage-1 item-spike: my EQS when that enemy owned the item by 15:00 vs not
            for item in q.fed.get(h, []):
                enemy = (w.select("match_id", "team").join(p.filter(pl.col("hero_id") == h), on="match_id",
                                                           suffix="_e").filter(pl.col("team_e") != pl.col("team")))
                own = self.buys.filter((pl.col("item_id") == item) & (pl.col("t_buy") <= 900)).select(
                    "match_id", "account_id").unique()
                ids = set(enemy.join(own, on=["match_id", "account_id"])["match_id"].to_list())
                has = w.filter(pl.col("match_id").is_in(list(ids)))["eqs"]
                no = w.filter(~pl.col("match_id").is_in(list(ids)))["eqs"]
                if has.len() >= C.FLIP_MIN_S1 and no.len() >= C.FLIP_MIN_S1:
                    row["flips"].append(flip(item, C.SRC_S1, "EQS", no, has, " by 15m"))
                elif has.len() or no.len():
                    row["flips_suppressed"].append(suppressed(item, C.SRC_S1, " by 15m", no.len(), has.len(),
                                                              C.FLIP_MIN_S1))
            row["source"] = src
            out.append(row)
        return out

    def run(self, q: Query) -> dict:
        nb, meta = self.neighbourhood(q)
        allrows = meta.pop("_all")
        items, delayed = self.counter_items(nb, allrows, q)
        return {"query": {"hero": self.hname(q.hero), "enemies": [self.hname(h) for h in q.enemies],
                          "lane": [self.hname(h) for h in q.lane],
                          "fed": {self.hname(h): [self.iname(i) for i in v] for h, v in q.fed.items()},
                          "state": q.state, "noob_mode": q.noob_mode, "k": q.k},
                "meta": meta, "receipts": self.receipts(nb, q), "counter_items": items, "delayed_core": delayed,
                "unusual": self.unusual(nb, q), "playstyle": self.playstyle(nb, q),
                "engage_avoid": self.traffic_light(q, allrows)}
