"""`collect.py prioritize`: re-order the remaining salted Stage 2 queue around a hero pool.

Writes two columns into `stage1_shortlist.parquet` (atomically, no rows dropped):

* `stage2_tier`  0 = already parsed (data/stage2 ∪ data/dryrun/stage2) or non-salted / permanently failed,
                 1 = Eternus lobby (avg badge ≥ 111) with a tier-A hero,
                 2 = Eternus lobby with a tier-B hero, 3 = other Eternus lobbies,
                 4 = remaining salted lobbies (avg badge < 111), pool heroes first.
* `stage2_rank`  1..N download order (null for tier 0). `collect.py` follows it when present.

Within a tier the order is the best PPS of the pool heroes that put the match in that tier (tiers 1, 2, and the
pool half of 4), else the lobby's top PPS.
"""

from __future__ import annotations

import json
from pathlib import Path

import polars as pl

from .config import ETERNUS_MIN_BADGE

DEFAULT_A = "Victor,Deadman Danny"
DEFAULT_B = "Shiv,Dynamo,Grey Talon,Holliday"


def _hero_ids(out: Path, names: str) -> dict[int, str]:
    cvs = sorted((out / "patch_assets").iterdir(), key=lambda p: int(p.name))
    heroes = json.loads((cvs[-1] / "heroes.json").read_text())
    by_name = {h["name"].lower(): (int(h["id"]), h["name"]) for h in heroes}
    res = {}
    for n in filter(None, (s.strip() for s in names.split(","))):
        if n.lower() not in by_name:
            raise SystemExit(f"unknown hero {n!r}")
        hid, name = by_name[n.lower()]
        res[hid] = name
    return res


def _done_ids(out: Path) -> set[int]:
    ids: set[int] = set()
    for root in (out / "stage2", out / "dryrun" / "stage2"):
        files = [f for f in (root / "matches").rglob("*.parquet")] if (root / "matches").exists() else []
        if files:
            ids |= set(pl.concat([pl.read_parquet(f, columns=["match_id"]) for f in files])["match_id"].to_list())
        fp = root / "failed_matches.parquet"
        if fp.exists():
            ids |= set(pl.read_parquet(fp).filter(~pl.col("retryable"))["match_id"].to_list())
    return ids


def prioritize(out: Path, tier_a: str = DEFAULT_A, tier_b: str = DEFAULT_B, write: bool = True,
               sec_per_replay: tuple[float, float] = (45, 60), kb_per_replay: float = 250) -> pl.DataFrame:
    out = out.resolve()
    a, b = _hero_ids(out, tier_a), _hero_ids(out, tier_b)
    pool = {**a, **b}
    short = pl.read_parquet(out / "stage1_shortlist.parquet")
    players = pl.read_parquet(out / "stage1_match_players.parquet", columns=["match_id", "hero_id", "pps"])
    done = _done_ids(out)

    def best_pps(ids) -> pl.DataFrame:
        return (players.filter(pl.col("hero_id").is_in(list(ids))).group_by("match_id")
                .agg(pl.col("pps").max()))

    s = (short.drop("stage2_tier", "stage2_rank", strict=False)
         .join(best_pps(a).rename({"pps": "pps_a"}), on="match_id", how="left")
         .join(best_pps(b).rename({"pps": "pps_b"}), on="match_id", how="left")
         .join(best_pps(pool).rename({"pps": "pps_pool"}), on="match_id", how="left"))
    salted = pl.col("demo_url").is_not_null() & ~pl.col("match_id").is_in(list(done))
    ete = pl.col("average_badge") >= ETERNUS_MIN_BADGE
    s = s.with_columns(
        stage2_tier=pl.when(~salted).then(0)
        .when(ete & pl.col("pps_a").is_not_null()).then(1)
        .when(ete & pl.col("pps_b").is_not_null()).then(2)
        .when(ete).then(3).otherwise(4).cast(pl.UInt8),
    ).with_columns(
        _key=pl.when(pl.col("stage2_tier") == 1).then(pl.col("pps_a"))
        .when(pl.col("stage2_tier") == 2).then(pl.col("pps_b"))
        .when(pl.col("stage2_tier") == 4).then(pl.coalesce("pps_pool", "top_pps"))
        .otherwise(pl.col("top_pps")),
        _pool_first=pl.col("pps_pool").is_null(),  # False sorts first: pool lobbies lead tier 4
    )
    q = (s.filter(pl.col("stage2_tier") > 0)
         .sort(["stage2_tier", "_pool_first", "_key"], descending=[False, False, True], nulls_last=True)
         .with_row_index("stage2_rank", offset=1)
         .select("match_id", pl.col("stage2_rank").cast(pl.UInt32)))
    s = s.join(q, on="match_id", how="left")
    final = (s.sort(["stage2_rank", "priority"], nulls_last=True)
             .select(*short.drop("stage2_tier", "stage2_rank", strict=False).columns, "stage2_tier", "stage2_rank"))
    assert final.height == short.height and final["match_id"].n_unique() == short.height

    _report(final, players, a, b, pool, done, sec_per_replay, kb_per_replay)
    if write:
        path = out / "stage1_shortlist.parquet"
        tmp = path.with_name(path.name + ".tmp")
        final.write_parquet(tmp, compression="zstd", statistics=True)
        tmp.replace(path)
        print(f"\nwrote {path} ({final.height:,} rows; {int(final['stage2_rank'].is_not_null().sum())} ranked)")
    return final


def _report(final, players, a, b, pool, done, spr, kbr) -> None:
    rem = final.filter(pl.col("stage2_tier") > 0)
    ete = pl.col("average_badge") >= ETERNUS_MIN_BADGE
    n_e, n_o = rem.filter(ete).height, rem.filter(~ete).height
    print(f"remaining salted, un-downloaded: {rem.height}  (strict Eternus avg≥111: {n_e} · avg<111: {n_o})"
          f"  · already parsed/indexed: {len(done)}")
    hp = players.select("match_id", "hero_id").unique()
    rem_e = set(rem.filter(ete)["match_id"].to_list())
    rem_o = set(rem.filter(~ete)["match_id"].to_list())
    print(f"\n{'hero':<15}{'indexed':>9}{'rem ≥111':>10}{'rem <111':>10}{'projected':>11}")
    for hid, name in pool.items():
        ms = set(hp.filter(pl.col("hero_id") == hid)["match_id"].to_list())
        i, e, o = len(ms & done), len(ms & rem_e), len(ms & rem_o)
        print(f"{name:<15}{i:>9}{e:>10}{o:>10}{i + e + o:>11}")
    for t in (1, 2, 3, 4):
        print(f"  tier {t}: {rem.filter(pl.col('stage2_tier') == t).height}")
    union = hp.filter(pl.col("hero_id").is_in(list(pool)) & pl.col("match_id").is_in(rem["match_id"].to_list()))[
        "match_id"].n_unique()
    n12 = rem.filter(pl.col("stage2_tier") <= 2).height
    eta = lambda n: f"{n * spr[0] / 3600:.1f}–{n * spr[1] / 3600:.1f} h"  # noqa: E731
    print(f"\nremaining with ≥1 pool hero (union): {union}  · tiers 1–2 (Eternus+pool): {n12}")
    print(f"ETA @ {spr[0]:.0f}–{spr[1]:.0f}s/replay: tiers 1–2 {eta(n12)} · full queue {eta(rem.height)}")
    tot = len(done) + rem.height
    print(f"projected Stage 2 replays {tot} → Parquet ≈ {tot * kbr / 1024:.1f} MB (@ {kbr:.0f} KB/replay)")
