"""Loaders. Enforced rules:
* Stage 2 = union of data/stage2 and data/dryrun/stage2 (data/stage2 wins per match_id); a match only counts once
  its `matches` row exists (the collector flushes `matches` last = commit marker). `*.tmp` files are never read and a
  file that disappears mid-read (compaction swap) triggers a re-scan, so this is safe while the collector runs.
* Stage 1 / Stage 2 items are restricted to items.json `type == "upgrade"` (Stage 1 `items` also holds abilities).
* ability_events are deduplicated to the earliest t_sec per (match_id, account_id, ability_id, level).
* Pools: tier1_strict = player_badge ≥ 111; tier2_fallback = name-linked leaderboard account with badge < 111.
"""
from __future__ import annotations

import json
import re
import time
from functools import lru_cache
from pathlib import Path

import polars as pl

from . import config as C

STAGE2_ROOTS = [C.DATA / "stage2", C.DATA / "dryrun" / "stage2"]
_CV_RE = re.compile(r"client_version=(\d+)")


# ── assets ───────────────────────────────────────────────────────────────────────────────────────────────────
def asset_versions() -> list[int]:
    root = C.DATA / "patch_assets"
    return sorted(int(p.name) for p in root.iterdir() if p.is_dir() and (p / "items.json").exists())


def latest_cv() -> int:
    return asset_versions()[-1]


@lru_cache(maxsize=None)
def items_json(cv: int) -> dict[int, dict]:
    return {int(i["id"]): i for i in json.loads((C.DATA / "patch_assets" / str(cv) / "items.json").read_text())}


@lru_cache(maxsize=None)
def heroes_json(cv: int) -> dict[int, dict]:
    return {int(h["id"]): h for h in json.loads((C.DATA / "patch_assets" / str(cv) / "heroes.json").read_text())}


def upgrade_items(cv: int) -> dict[int, dict]:
    return {k: v for k, v in items_json(cv).items() if v.get("type") == "upgrade"}


def all_upgrade_ids() -> set[int]:
    return {k for cv in asset_versions() for k in upgrade_items(cv)}


def item_name(item_id: int, cv: int | None = None) -> str:
    for v in ([cv] if cv else []) + asset_versions()[::-1]:
        it = items_json(v).get(int(item_id))
        if it:
            return it.get("name") or it.get("class_name") or str(item_id)
    return str(item_id)


def hero_names(cv: int | None = None) -> dict[int, str]:
    return {k: v["name"] for k, v in heroes_json(cv or latest_cv()).items()}


def resolve_hero(token: str, cv: int | None = None) -> int:
    names = hero_names(cv)
    t = token.strip()
    if t.isdigit() and int(t) in names:
        return int(t)
    norm = lambda s: re.sub(r"[^a-z0-9]", "", s.lower())
    exact = [k for k, v in names.items() if norm(v) == norm(t)]
    if exact:
        return exact[0]
    pref = [k for k, v in names.items() if norm(v).startswith(norm(t))]
    if len(pref) == 1:
        return pref[0]
    raise SystemExit(f"unknown/ambiguous hero {token!r} (candidates: {[names[k] for k in pref] or 'none'})")


def resolve_item(token: str, cv: int | None = None) -> int:
    ups = upgrade_items(cv or latest_cv())
    t = token.strip()
    if t.isdigit() and int(t) in ups:
        return int(t)
    norm = lambda s: re.sub(r"[^a-z0-9]", "", s.lower())
    exact = [k for k, v in ups.items() if norm(v.get("name", "")) == norm(t) or norm(v["class_name"]) == norm(t)]
    pref = exact or [k for k, v in ups.items() if v.get("shopable") and norm(v.get("name", "")).startswith(norm(t))]
    if len(pref) == 1 or exact:
        return pref[0]
    raise SystemExit(f"unknown/ambiguous item {token!r} (candidates: {[ups[k]['name'] for k in pref][:8] or 'none'})")


# ── Stage 1 ──────────────────────────────────────────────────────────────────────────────────────────────────
def pool_tier_expr() -> pl.Expr:
    return (pl.when(pl.col("player_badge") >= C.ETERNUS_MIN_BADGE).then(pl.lit("tier1_strict"))
            .when(pl.col("lb_rank").is_not_null()).then(pl.lit("tier2_fallback"))
            .otherwise(pl.lit(None, pl.String)))


@lru_cache(maxsize=1)
def stage1_players() -> pl.DataFrame:
    df = pl.read_parquet(C.DATA / "stage1_match_players.parquet")
    return df.with_columns(pool_tier=pool_tier_expr())


def _item_type_map() -> dict[int, str]:
    out: dict[int, str] = {}
    for cv in asset_versions():
        for k, v in items_json(cv).items():
            out[k] = v.get("type", "?")
    return out


@lru_cache(maxsize=1)
def stage1_item_rows() -> pl.DataFrame:
    """All Stage 1 item rows (upgrades AND ability entries) with `kind`."""
    p = stage1_players().select("match_id", "account_id", "hero_id", "team", "client_version", "items")
    ex = p.explode("items").drop_nulls("items").unnest("items")
    return ex.with_columns(kind=pl.col("item_id").replace_strict(_item_type_map(), default="unknown",
                                                                 return_dtype=pl.String))


def stage1_upgrade_buys() -> pl.DataFrame:
    """One row per upgrade-item acquisition: t_buy, t_gone (sold/consumed time or null), sold flag."""
    ex = stage1_item_rows().filter(pl.col("kind") == "upgrade")
    return ex.select(
        "match_id", "account_id", "hero_id", "team", "client_version", "item_id",
        t_buy=pl.col("game_time_s"),
        t_gone=pl.when(pl.col("sold_time_s") > 0).then(pl.col("sold_time_s")),
        sold=(pl.col("sold_time_s") > 0) & ~pl.col("consumed"),
        consumed="consumed",
    )


def stage1_ability_points() -> pl.DataFrame:
    """Ability unlocks (level 0) and upgrades (level 1..3) from Stage 1 item history."""
    ex = stage1_item_rows().filter(pl.col("kind") == "ability").sort("match_id", "account_id", "game_time_s")
    ex = ex.with_columns(level=(pl.col("upgrade_id") != 0).cast(pl.Int32).cum_sum()
                         .over("match_id", "account_id", "item_id").cast(pl.UInt8))
    return ex.select("match_id", "account_id", "hero_id", t_sec=pl.col("game_time_s").cast(pl.Float32),
                     ability_id="item_id", level="level")


# ── Stage 2 ──────────────────────────────────────────────────────────────────────────────────────────────────
def _files(root: Path, table: str) -> list[Path]:
    d = root / table
    if not d.exists():
        return []
    return sorted(p for p in d.rglob("*.parquet") if not p.name.endswith(".tmp"))


def _read_table(root: Path, table: str, retries: int = 5) -> pl.DataFrame | None:
    for attempt in range(retries):
        try:
            frames = []
            for f in _files(root, table):
                df = pl.read_parquet(f)
                mcv = _CV_RE.search(str(f))
                if mcv and "client_version" not in df.columns:
                    df = df.with_columns(client_version=pl.lit(int(mcv.group(1)), pl.UInt32))
                frames.append(df)
            return pl.concat(frames, how="diagonal_relaxed") if frames else None
        except (FileNotFoundError, OSError):
            time.sleep(0.5 * (attempt + 1))   # compaction swapped files under us: re-scan
    raise RuntimeError(f"could not read {root / table} consistently")


@lru_cache(maxsize=None)
def stage2(table: str) -> pl.DataFrame:
    """Committed Stage 2 rows for `table`, union of roots, first root wins per match_id."""
    seen: set[int] = set()
    out = []
    for root in STAGE2_ROOTS:
        mt = _read_table(root, "matches")
        if mt is None:
            continue
        committed = set(mt["match_id"].to_list()) - seen
        if not committed:
            continue
        df = mt if table == "matches" else _read_table(root, table)
        if df is not None:
            out.append(df.filter(pl.col("match_id").is_in(list(committed))))
        seen |= committed
    if not out:
        return pl.DataFrame()
    df = pl.concat(out, how="diagonal_relaxed")
    if table == "ability_events":
        df = (df.sort("t_sec").group_by("match_id", "account_id", "ability_id", "level", maintain_order=True)
              .agg(pl.all().first()))
    if table == "item_events":
        df = df.filter(pl.col("item_id").is_in(list(all_upgrade_ids())))
    return df


def stage2_match_ids() -> set[int]:
    m = stage2("matches")
    return set(m["match_id"].to_list()) if m.height else set()


def clear_cache() -> None:
    stage2.cache_clear()
    stage1_players.cache_clear()
    stage1_item_rows.cache_clear()


def write_parquet(df: pl.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    df.write_parquet(tmp, compression="zstd", compression_level=9)
    tmp.replace(path)


def write_json(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, ensure_ascii=False))
    tmp.replace(path)
