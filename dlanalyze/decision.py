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
    def s2_encounters(self, q: Query) -> pl.DataFrame | None:
        """ALL proximity encounter windows of the queried hero's high-EQS players (eqs ≥ GOOD_EQS), with numbers
        bucket. Eng% uses every window (walk-aways included); trade/WTE use every window where a fight occurred
        (pro- OR enemy-initiated), so ambushes and lost duels are not removed by first-hit selection.
        WTE (won the exchange) = survived the 10 s window AND (got the kill OR trade efficiency > 0.5)."""
        if self.enc is None or not self.enc.height or "fight_occurred" not in self.enc.columns:
            return None
        bucket = pl.lit(None, pl.String)
        for name, vals in reversed(list(C.S2_BUCKETS.items())):
            bucket = pl.when(pl.col("numbers").is_in(list(vals))).then(pl.lit(name)).otherwise(bucket)
        return (self.enc.filter(pl.col("hero_id") == q.hero)
                .join(self.eqs.select("match_id", "account_id", "eqs"), on=["match_id", "account_id"])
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
        base = {}
        if e2 is not None and e2.height:
            for bk in C.S2_BUCKETS:
                x = e2.filter(pl.col("bucket") == bk)
                if x.height >= C.S2_MIN_N and x["fight"].sum() >= C.S2_MIN_N:
                    base[bk] = self._base(x)
            base["s2_all"] = self._base(e2)

        def s2_cell(x: pl.DataFrame, bk: str) -> dict | None:
            if not x.height:
                return None
            if bk not in base or x.height < C.S2_MIN_N:
                return {"n_win": x.height, "light": None, "source": C.SRC_S2}
            return self._s2_judge(x, base[bk])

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
            has_s2 = any(row[bk] and row[bk].get("light") for bk in C.S2_BUCKETS)
            row["source"] = "S2 calibrated + S1 prior" if has_s2 else "S1 prior (S2 thin)"
            out.append(row)
        return out, base

    def run(self, q: Query) -> dict:
        nb, meta = self.neighbourhood(q)
        allrows = meta.pop("_all")
        items, delayed = self.counter_items(nb, allrows, q)
        ea, ea_base = self.traffic_light(q, allrows)
        play, play_meta = self.playstyle(nb, q, allrows)
        return {"query": {"hero": self.hname(q.hero), "enemies": [self.hname(h) for h in q.enemies],
                          "lane": [self.hname(h) for h in q.lane],
                          "fed": {self.hname(h): [self.iname(i) for i in v] for h, v in q.fed.items()},
                          "state": q.state, "noob_mode": q.noob_mode, "k": q.k},
                "meta": meta, "receipts": self.receipts(nb, q), "counter_items": items, "delayed_core": delayed,
                "unusual": self.unusual(nb, q), "playstyle": play, "playstyle_replay_nb": play_meta,
                "engage_avoid": ea, "engage_baseline": ea_base}
