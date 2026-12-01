"""Stage 1: remote predicate/projection pushdown over the Data Lake match_player table.

Nothing is bulk-downloaded: DuckDB issues HTTP range requests for just the column chunks
of the Parquet files whose manifest stats overlap the patch window.
"""

from __future__ import annotations

import datetime as dt
import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import duckdb
import polars as pl

from .assets import VersionMap
from .config import (
    API,
    ETERNUS_MIN_BADGE,
    MIN_DURATION_S,
    PRO_LOBBY_MIN_BADGE,
    PPS_COMPONENTS,
    STAGE1_COLUMNS,
    VALVE_APP_ID,
)
from .http import HTTPFail, PoliteClient


@dataclass
class Stage1Result:
    players: pl.DataFrame
    shortlist: pl.DataFrame
    stats: dict = field(default_factory=dict)


def connect(threads: int = 16) -> duckdb.DuckDBPyConnection:
    con = duckdb.connect()
    con.sql("INSTALL httpfs; LOAD httpfs;")
    con.sql(f"SET TimeZone='UTC'; SET threads={threads}; SET http_retries=5; SET http_timeout=120000;")
    try:
        con.sql("SET enable_http_metadata_cache=true;")
    except duckdb.Error:
        pass
    return con


def _sql_list(urls: list[str]) -> str:
    return "[" + ",".join("'" + u.replace("'", "''") + "'" for u in urls) + "]"


def candidate_files(manifest: dict, since: dt.datetime, max_files: int | None = None) -> tuple[list[str], dict]:
    """Prune match_player files with manifest stats.

    base files carry min/max_start_time; residual/delta files only carry a created_at window
    (lo/hi), and created_at >= start_time, so hi < since means no row can qualify.
    """
    pub = manifest["public_url"]
    s = int(since.timestamp())
    files = manifest["tables"]["match_player"]["files"]
    keep = [
        f for f in files
        if (f["kind"] == "base" and f.get("max_start_time", 0) >= s) or (f["kind"] != "base" and f.get("hi", 0) >= s)
    ]
    keep.sort(key=lambda f: f.get("hi", f.get("max_start_time", 0)), reverse=True)
    if max_files:
        keep = keep[:max_files]
    stats = {
        "files_total": len(files),
        "files_selected": len(keep),
        "bytes_total_selected_files": sum(f["bytes"] for f in keep),
        "bytes_total_table": sum(f["bytes"] for f in files),
    }
    return [f"{pub}/{f['key']}" for f in keep], stats


def query_candidates(con: duckdb.DuckDBPyConnection, urls: list[str], since: dt.datetime) -> pl.DataFrame:
    cols = ", ".join(f'"{c}"' for c in STAGE1_COLUMNS)
    sql = f"""
    WITH raw AS (
      SELECT {cols},
             list_extract("stats.player_damage", -1) AS hero_damage,
             list_extract("stats.boss_damage", -1)   AS objective_damage,
             -- full purchase history (items + ability unlocks; filter with patch_assets items.json type)
             list_transform(
               list_zip("items.game_time_s", "items.item_id", "items.sold_time_s", "items.flags", "items.upgrade_id"),
               lambda s: struct_pack(game_time_s := s[1], item_id := s[2], sold_time_s := s[3],
                                     consumed := s[4] = 1, upgrade_id := s[5])
             ) AS items
      FROM read_parquet({_sql_list(urls)}, union_by_name = true)
      WHERE start_time >= TIMESTAMPTZ '{since.isoformat()}'
        AND match_mode = 'Ranked' AND game_mode = 'Normal'
        AND duration_s >= {MIN_DURATION_S}
    ),
    dedup AS (  -- newest created_at row per (match_id, account_id)
      SELECT * FROM raw
      QUALIFY row_number() OVER (PARTITION BY match_id, account_id ORDER BY created_at DESC) = 1
    )
    SELECT * FROM dedup
    QUALIFY max(coalesce(average_badge, 0)) OVER (PARTITION BY match_id) >= {ETERNUS_MIN_BADGE}
         OR max(coalesce(player_rank_initial_display_rank, 0)) OVER (PARTITION BY match_id) >= {ETERNUS_MIN_BADGE}
    """
    return con.sql(sql).pl()


def leaderboard_accounts(con: duckdb.DuckDBPyConnection, manifest: dict, since: dt.datetime) -> pl.DataFrame:
    """Leaderboard rows carry no account_id, only account_name. Link names to account_ids via
    steam_profile_observed_names (names seen in matches since the window start minus 14 days).
    Callers must additionally require an Eternus badge in the match before trusting a link."""
    pub = manifest["public_url"]
    lb = [f"{pub}/{f['key']}" for f in manifest["tables"]["leaderboard"]["files"]]
    obs = [f"{pub}/{f['key']}" for f in manifest["tables"]["steam_profile_observed_names"]["files"]]
    obs_since = (since - dt.timedelta(days=14)).isoformat()
    sql = f"""
    WITH lb AS (
      SELECT region::VARCHAR AS region, account_name, rank
      FROM read_parquet({_sql_list(lb)})
      WHERE account_name IS NOT NULL AND account_name <> ''
      QUALIFY fetched_at = max(fetched_at) OVER (PARTITION BY region)
    ),
    obs AS (  -- only names observed on exactly one account in the window (drops collisions)
      SELECT observed_name, any_value(account_id) AS account_id
      FROM read_parquet({_sql_list(obs)})
      WHERE observed_at >= TIMESTAMPTZ '{obs_since}'
      GROUP BY observed_name
      HAVING count(DISTINCT account_id) = 1
    )
    SELECT obs.account_id, min(lb.rank) AS lb_rank, any_value(lb.region) AS lb_region, any_value(lb.account_name) AS lb_name
    FROM lb JOIN obs ON obs.observed_name = lb.account_name
    GROUP BY obs.account_id
    HAVING count(DISTINCT lb.account_name) = 1
    """
    return con.sql(sql).pl()


def apply_filters(df: pl.DataFrame, lb: pl.DataFrame, rank_filter: str) -> tuple[pl.DataFrame, dict]:
    df = df.with_columns(
        pl.col("player_rank_initial_display_rank").alias("player_badge"),
        pl.col("team").replace_strict({"Team0": 0, "Team1": 1}, default=None, return_dtype=pl.UInt8).alias("team"),
        pl.col("winning_team").replace_strict({"Team0": 0, "Team1": 1}, default=None, return_dtype=pl.UInt8),
    ).drop("player_rank_initial_display_rank")
    df = df.join(lb, on="account_id", how="left").with_columns(
        lb_verified=pl.col("lb_rank").is_not_null() & (pl.col("player_badge").fill_null(0) >= ETERNUS_MIN_BADGE),
        # entered at Eternus badge, or is a (uniquely name-linked) current leaderboard account
        is_eternus_player=(pl.col("player_badge").fill_null(0) >= ETERNUS_MIN_BADGE) | pl.col("lb_rank").is_not_null(),
    )
    m = df.group_by("match_id").agg(
        n_players=pl.len(),
        n_team0=(pl.col("team") == 0).sum(),
        any_abandon=(pl.col("abandon_match_time_s") > 0).any(),
        penalized=pl.col("player_match_outcome").is_in(["Penalized", "PenalizedParty", "NotScored"]).any(),
        outcome_ok=(pl.col("match_outcome").first() == "TeamWin") & pl.col("winning_team").first().is_not_null(),
        not_scored=pl.col("not_scored").fill_null(False).any(),
        eternus_lobby=pl.col("average_badge").max().fill_null(0) >= ETERNUS_MIN_BADGE,
        n_eternus_players=(pl.col("player_badge").fill_null(0) >= ETERNUS_MIN_BADGE).sum(),
        has_verified_pro=pl.col("lb_verified").any(),
        lobby_badge=pl.col("average_badge").max().fill_null(0),
    )
    stats = {"stage1_candidate_matches": m.height}
    quality = (
        (pl.col("n_players") == 12) & (pl.col("n_team0") == 6) & ~pl.col("any_abandon")
        & ~pl.col("penalized") & pl.col("outcome_ok") & ~pl.col("not_scored")
    )
    rank = {
        "lobby": pl.col("eternus_lobby"),
        "leaderboard": pl.col("has_verified_pro") & (pl.col("lobby_badge") >= PRO_LOBBY_MIN_BADGE),
        "either": pl.col("eternus_lobby") | (pl.col("has_verified_pro") & (pl.col("lobby_badge") >= PRO_LOBBY_MIN_BADGE)),
    }[rank_filter]
    stats["dropped_quality"] = m.filter(~quality).height
    keep = m.filter(quality & rank)
    stats["eternus_matches"] = keep.height
    stats["eternus_lobby_matches"] = keep["eternus_lobby"].sum()
    stats["matches_with_verified_pro"] = keep["has_verified_pro"].sum()
    out = df.join(keep.select("match_id", "eternus_lobby", "n_eternus_players", "has_verified_pro"), on="match_id")
    return out, stats


def add_client_version(df: pl.DataFrame, vmap: VersionMap) -> pl.DataFrame:
    versions = pl.DataFrame(
        {"version_start": vmap._times, "client_version": vmap._versions},
        schema={"version_start": pl.Datetime("us", "UTC"), "client_version": pl.UInt32},
    ).sort("version_start")
    df = df.with_columns(pl.col("start_time").dt.convert_time_zone("UTC").dt.cast_time_unit("us"))
    return df.sort("start_time").join_asof(versions, left_on="start_time", right_on="version_start").drop("version_start")


def compute_pps(df: pl.DataFrame) -> pl.DataFrame:
    """Hero-Normalized Individual Performance Score (outcome-agnostic).

    z-score each rate within hero_id across the Stage 1 Eternus population, invert deaths,
    and average the five components."""
    minutes = pl.col("duration_s").cast(pl.Float64) / 60.0
    df = df.with_columns(team_kills=pl.col("kills").sum().over("match_id", "team")).with_columns(
        souls_pm=pl.col("net_worth") / minutes,
        hero_dmg_pm=pl.col("hero_damage").fill_null(0) / minutes,
        obj_dmg_pm=pl.col("objective_damage").fill_null(0) / minutes,
        kill_participation=pl.when(pl.col("team_kills") > 0)
        .then((pl.col("kills") + pl.col("assists")) / pl.col("team_kills"))
        .otherwise(0.0),
        deaths_pm=pl.col("deaths") / minutes,
    )
    zs = []
    for c in PPS_COMPONENTS:
        mu, sd = pl.col(c).mean().over("hero_id"), pl.col(c).std().over("hero_id")
        z = pl.when(sd > 0).then((pl.col(c) - mu) / sd).otherwise(0.0)
        if c == "deaths_pm":
            z = -z
        zs.append(z.alias(f"z_{c}"))
    df = df.with_columns(zs).with_columns(
        pps=pl.mean_horizontal([f"z_{c}" for c in PPS_COMPONENTS]),
        hero_n=pl.len().over("hero_id"),
    )
    return df.with_columns(
        pps_hero_pctile=(pl.col("pps").rank("average").over("hero_id") / pl.col("hero_n")).cast(pl.Float32)
    )


def add_matchups(df: pl.DataFrame) -> pl.DataFrame:
    teams = df.group_by("match_id", "team").agg(pl.col("hero_id").sort().alias("team_heroes"))
    enemy = teams.with_columns((1 - pl.col("team")).cast(pl.UInt8).alias("team")).rename({"team_heroes": "enemy_hero_ids"})
    lanes = (
        df.group_by("match_id", "team", "assigned_lane").agg(pl.col("hero_id").sort().alias("lane_opp_hero_ids"))
        .with_columns((1 - pl.col("team")).cast(pl.UInt8).alias("team"))
    )
    return (
        df.join(teams, on=["match_id", "team"], how="left")
        .join(enemy, on=["match_id", "team"], how="left")
        .join(lanes, on=["match_id", "team", "assigned_lane"], how="left")
        .with_columns(
            ally_hero_ids=pl.col("team_heroes").list.set_difference(pl.concat_list(pl.col("hero_id"))),
            lane_opp_hero_ids=pl.col("lane_opp_hero_ids").fill_null(pl.lit([], dtype=pl.List(pl.UInt8))),
        )
        .drop("team_heroes")
    )


def fetch_salts(con, manifest: dict, api: PoliteClient, match_ids: list[int], api_fallback_cap: int) -> tuple[pl.DataFrame, dict]:
    pub = manifest["public_url"]
    urls = [f"{pub}/{f['key']}" for f in manifest["tables"]["match_salts"]["files"]]
    ids = pl.DataFrame({"match_id": match_ids}, schema={"match_id": pl.UInt64})
    con.register("wanted_ids", ids)
    snap = con.sql(f"""
        SELECT s.match_id, s.cluster_id, s.metadata_salt, s.replay_salt
        FROM read_parquet({_sql_list(urls)}) s SEMI JOIN wanted_ids w ON s.match_id = w.match_id
        QUALIFY row_number() OVER (PARTITION BY s.match_id ORDER BY (s.replay_salt IS NOT NULL) DESC, s.created_at DESC) = 1
    """).pl()
    con.unregister("wanted_ids")
    missing = [m for m in match_ids if m not in set(snap["match_id"].to_list())][:api_fallback_cap]
    rows, api_hits = [], 0
    for mid in missing:  # /v1/matches/{id}/salts: DB path is 100 req/s; never hit the 3 req/h Steam path
        try:
            r = api.get_json(f"{API}/v1/matches/{mid}/salts", params={"disable_steam": "true"})
            rows.append({k: r.get(k) for k in ("match_id", "cluster_id", "metadata_salt", "replay_salt")})
            api_hits += 1
        except HTTPFail:
            pass
    if rows:
        snap = pl.concat([snap, pl.DataFrame(rows, schema=snap.schema)])
    stats = {"salts_from_snapshot": snap.height - len(rows), "salts_from_api": api_hits, "salts_api_queried": len(missing)}
    return snap, stats


def build_shortlist(players: pl.DataFrame, salts: pl.DataFrame, hero_id: int | None) -> pl.DataFrame:
    focus = players if hero_id is None else players.filter(pl.col("hero_id") == hero_id)
    top = (
        focus.sort("pps", descending=True)
        .group_by("match_id", maintain_order=True)
        .agg(
            pl.col("account_id").first().alias("top_account_id"),
            pl.col("hero_id").first().alias("top_hero_id"),
            pl.col("pps").first().alias("top_pps"),
            pl.col("won").first().alias("top_won"),
            pl.col("lb_verified").first().alias("top_lb_verified"),
        )
    )
    per_match = players.group_by("match_id").agg(
        pl.col("start_time").first(),
        pl.col("client_version").first(),
        pl.col("average_badge").first(),
        pl.col("duration_s").first(),
        pl.col("winning_team").first(),
        pl.col("eternus_lobby").first(),
        pl.col("has_verified_pro").first(),
        (pl.col("pps") > 1.0).sum().alias("n_players_pps_gt1"),
        pl.col("hero_id").sort().alias("hero_ids"),
    )
    sl = (
        top.join(per_match, on="match_id")
        .join(salts, on="match_id", how="left")
        .with_columns(
            demo_url=pl.when(pl.col("replay_salt").is_not_null() & pl.col("cluster_id").is_not_null())
            .then(
                pl.format(
                    "http://replay{}.valve.net/{}/{}_{}.dem.bz2",
                    pl.col("cluster_id"), pl.lit(VALVE_APP_ID), pl.col("match_id"), pl.col("replay_salt"),
                )
            )
            .otherwise(None)
        )
        .sort(["top_pps", "start_time"], descending=[True, True])
        .with_row_index("priority", offset=1)
    )
    return sl


def run_stage1(
    *, con, api: PoliteClient, manifest: dict, vmap: VersionMap, since: dt.datetime, out_dir: Path,
    rank_filter: str, hero_id: int | None, max_demos: int, max_files: int | None, log,
) -> Stage1Result:
    t0 = time.time()
    urls, stats = candidate_files(manifest, since, max_files)
    log(f"[stage1] {stats['files_selected']}/{stats['files_total']} match_player files overlap window "
        f"({stats['bytes_total_selected_files'] / 1e9:.1f} GB of {stats['bytes_total_table'] / 1e9:.0f} GB; "
        f"only ~3% of that is fetched via column projection)")
    raw = query_candidates(con, urls, since)
    log(f"[stage1] pushdown query: {raw.height:,} deduped player rows in {raw['match_id'].n_unique():,} candidate matches "
        f"({time.time() - t0:.0f}s)")
    lb = leaderboard_accounts(con, manifest, since)
    log(f"[stage1] leaderboard name->account links: {lb.height:,}")
    players, fstats = apply_filters(raw, lb, rank_filter)
    stats.update(fstats)
    players = add_client_version(players, vmap)
    players = add_matchups(compute_pps(players)).sort("match_id", "team", "player_slot")
    log(f"[stage1] Eternus matches after quality+rank filter: {stats['eternus_matches']:,} "
        f"(lobby≥111: {stats['eternus_lobby_matches']:,}, with verified leaderboard pro: {stats['matches_with_verified_pro']:,}); "
        f"dropped by quality: {stats['dropped_quality']:,}")

    focus_ids = players if hero_id is None else players.filter(pl.col("hero_id") == hero_id)
    order = focus_ids.group_by("match_id").agg(pl.col("pps").max()).sort("pps", descending=True)["match_id"].to_list()
    salts, sstats = fetch_salts(con, manifest, api, order, api_fallback_cap=max(200, 3 * max_demos))
    stats.update(sstats)
    shortlist = build_shortlist(players, salts, hero_id)
    stats["shortlist_matches"] = shortlist.height
    stats["shortlist_with_replay"] = shortlist["demo_url"].is_not_null().sum()
    stats["stage1_seconds"] = round(time.time() - t0, 1)
    log(f"[stage1] shortlist: {stats['shortlist_matches']:,} matches, {stats['shortlist_with_replay']:,} with a replay salt")

    out_dir.mkdir(parents=True, exist_ok=True)
    players.write_parquet(out_dir / "stage1_match_players.parquet", compression="zstd", compression_level=9)
    shortlist.write_parquet(out_dir / "stage1_shortlist.parquet", compression="zstd", compression_level=9)
    (out_dir / "stage1_meta.json").write_text(json.dumps(
        {"since": since.isoformat(), "rank_filter": rank_filter, "hero_id": hero_id,
         "generated_at": dt.datetime.now(dt.timezone.utc).isoformat(), "manifest_version": manifest.get("version"),
         **{k: (int(v) if hasattr(v, "__int__") and not isinstance(v, float) else v) for k, v in stats.items()}},
        indent=2, default=str))
    return Stage1Result(players, shortlist, stats)
