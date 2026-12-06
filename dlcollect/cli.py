"""CLI: `collect.py [flags]` runs Stage 1 + Stage 2; `collect.py discover` runs Stage 0."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import polars as pl

from . import stage1
from .assets import fetch_version_map, load_asset, snapshot_assets
from .config import DEFAULT_SINCE, MANIFEST_URL, WIDE_SINCE, parse_utc
from .discover import run_discover
from .http import PoliteClient
from .modflags import build_flag_map, save_legend
from .sink import TABLES, Sink
from .stage2 import (
    BOON_VERSION,
    MatchContext,
    cleanup_tmp_dirs,
    leftover_replays,
    run_stage2,
)


def log(msg: str) -> None:
    print(f"{time.strftime('%H:%M:%S')} {msg}", flush=True)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="collect.py", description="Deadlock Eternus slim telemetry collector")
    p.add_argument("--since", default=DEFAULT_SINCE, help=f"patch cutoff, UTC ISO8601 (default {DEFAULT_SINCE})")
    p.add_argument("--wide-patch", action="store_true", help=f"widen window to {WIDE_SINCE} (major balance cycle)")
    p.add_argument("--hero", help="hero id or name: shortlist only matches with this hero, ranked by its PPS")
    p.add_argument("--max-demos", type=int, default=100)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--out-dir", type=Path, default=Path("./data"))
    p.add_argument("--dry-run", action="store_true", help="Stage 1 + exactly one real replay through Stage 2, with checks")
    p.add_argument("--rank-filter", choices=["either", "lobby", "leaderboard"], default="either",
                   help="lobby: avg badge ≥ Eternus I; leaderboard: has a verified leaderboard pro (Ascendant+ lobby); "
                        "either (default): lobby OR leaderboard")
    p.add_argument("--skip-stage1", action="store_true", help="reuse existing stage1_*.parquet")
    p.add_argument("--retry-failed", action="store_true", help="also retry permanently failed match_ids")
    p.add_argument("--flush-every", type=int, default=25, help="matches buffered per Parquet flush")
    p.add_argument("--replay-interval", type=float, default=1.0, help="min seconds between replay download starts")
    p.add_argument("--extract-macro", action="store_true", default=False,
                   help="also write opt-in macro tables (soul_events, objective_events, player_macro_1hz) for future "
                        "patches; default off so active/resumed runs keep the exact five-table schema")
    p.add_argument("--max-files", type=int, default=None, help=argparse.SUPPRESS)  # dev: newest N lake files only
    return p


def resolve_hero(arg: str | None, heroes: list[dict]) -> int | None:
    if not arg:
        return None
    if arg.isdigit():
        return int(arg)
    norm = lambda s: "".join(ch for ch in s.lower() if ch.isalnum())  # noqa: E731
    for h in heroes:
        if norm(h["name"]) == norm(arg) or norm(h.get("class_name", "")) in (norm(arg), "hero" + norm(arg)):
            return int(h["id"])
    sys.exit(f"unknown hero {arg!r}; known: {sorted(h['name'] for h in heroes)}")


def fmt_bytes(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:,.1f} {unit}"
        n /= 1024
    return f"{n} B"


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "discover":
        dp = argparse.ArgumentParser(prog="collect.py discover")
        dp.add_argument("--out-dir", type=Path, default=Path("./data"))
        dp.add_argument("--since", default=DEFAULT_SINCE)
        dp.add_argument("--sample-dem", help="local .dem to list boon dataset columns")
        a = dp.parse_args(argv[1:])
        run_discover(a.out_dir, a.since, a.sample_dem, log)
        return 0
    if argv and argv[0] == "prioritize":
        from .priority import DEFAULT_A, DEFAULT_B, prioritize
        pp = argparse.ArgumentParser(prog="collect.py prioritize",
                                     description="re-order the remaining salted Stage 2 queue around a hero pool")
        pp.add_argument("--out-dir", type=Path, default=Path("./data"))
        pp.add_argument("--tier-a", default=DEFAULT_A, help=f"priority-1 heroes (default {DEFAULT_A!r})")
        pp.add_argument("--tier-b", default=DEFAULT_B, help=f"priority-2 heroes (default {DEFAULT_B!r})")
        pp.add_argument("--dry-run", action="store_true", help="print the breakdown, do not rewrite the shortlist")
        a = pp.parse_args(argv[1:])
        prioritize(a.out_dir, a.tier_a, a.tier_b, write=not a.dry_run)
        return 0
    args = build_parser().parse_args(argv)
    return run(args)


def run(args) -> int:
    t0 = time.time()
    out: Path = args.out_dir.resolve()
    since = parse_utc(args.since)
    if args.wide_patch:
        since = min(since, parse_utc(WIDE_SINCE))
    log(f"window since {since.isoformat()} | boon {BOON_VERSION} | out {out}")

    api = PoliteClient(min_interval=0.05)
    manifest = api.get_json(MANIFEST_URL)
    vmap, infos, versions = fetch_version_map(api)
    latest_cv = vmap.latest
    snapshot_assets(api, out, latest_cv, infos, versions)
    hero_id = resolve_hero(args.hero, load_asset(out, latest_cv, "heroes"))
    log(f"manifest v{manifest['version']} | latest client_version {latest_cv} | hero filter {hero_id}")

    # ---------------- Stage 1
    s1_players, s1_short = out / "stage1_match_players.parquet", out / "stage1_shortlist.parquet"
    if args.skip_stage1 and s1_players.exists() and s1_short.exists():
        players, shortlist = pl.read_parquet(s1_players), pl.read_parquet(s1_short)
        s1_stats = json.loads((out / "stage1_meta.json").read_text()) if (out / "stage1_meta.json").exists() else {}
        log(f"[stage1] reusing {s1_players.name}: {players['match_id'].n_unique():,} matches")
    else:
        con = stage1.connect()
        res = stage1.run_stage1(
            con=con, api=api, manifest=manifest, vmap=vmap, since=since, out_dir=out, rank_filter=args.rank_filter,
            hero_id=hero_id, max_demos=args.max_demos, max_files=args.max_files, log=log,
        )
        players, shortlist, s1_stats = res.players, res.shortlist, res.stats
        con.close()

    # ---------------- per-patch assets, modifier legend, item catalog
    cvs = sorted({int(v) for v in shortlist["client_version"].drop_nulls().unique().to_list()} | {latest_cv})
    flag_maps, upgrade_ids = {}, {}
    s2_root = out / ("dryrun/stage2" if args.dry_run else "stage2")
    if args.dry_run and s2_root.exists():
        shutil.rmtree(s2_root)
    for cv in cvs:
        snapshot_assets(api, out, cv, infos, versions)
        fm, legend = build_flag_map(str(cv))
        flag_maps[cv] = fm
        save_legend(legend, out / "patch_assets" / str(cv) / "mod_flags.json")
        save_legend(legend, s2_root / "mod_flags" / f"client_version={cv}.json")
        upgrade_ids[cv] = {int(i["id"]) for i in load_asset(out, cv, "items") if i.get("type") == "upgrade"}
    api.close()

    teams = {
        mid: dict(zip(g["account_id"].to_list(), g["team"].to_list()))
        for (mid,), g in players.select("match_id", "account_id", "team").group_by("match_id")
    }

    def ctx_factory(r: dict) -> MatchContext:
        cv = int(r["client_version"] or latest_cv)
        return MatchContext(
            match_id=int(r["match_id"]), start_time=r["start_time"], client_version=cv,
            avg_rank=r["average_badge"], duration_s=int(r["duration_s"]), winning_team=r["winning_team"],
            team_by_account=teams.get(r["match_id"], {}), flag_map=flag_maps.get(cv, flag_maps[latest_cv]),
            upgrade_item_ids=upgrade_ids.get(cv), data_version=str(cv),
        )

    # ---------------- Stage 2
    sink = Sink(s2_root, flush_every=1 if args.dry_run else args.flush_every)
    tmp_dirs: set[Path] = set()
    parsed, failed = 0, {}
    try:
        if args.dry_run:
            for _ in range(5):  # first replay that is still downloadable and parses
                st = run_stage2(shortlist=shortlist, players=players, sink=sink, workers=1, max_demos=1,
                                ctx_factory=ctx_factory, retry_failed=False, log=log,
                                replay_interval=args.replay_interval, extract_macro=args.extract_macro)
                tmp_dirs |= st.tmp_dirs
                parsed += st.parsed
                for k, v in st.failed.items():
                    failed[k] = failed.get(k, 0) + v
                if st.parsed or not st.attempted:
                    break
        else:
            if "stage2_rank" in shortlist.columns:  # `collect.py prioritize` order; unranked rows last
                queue = shortlist.sort(["stage2_rank", "priority"], nulls_last=True)
                log(f"[stage2] following stage2_rank from `collect.py prioritize` "
                    f"({int(shortlist['stage2_rank'].is_not_null().sum())} ranked)")
            else:
                # Eternus-average lobbies first, then by PPS (still includes high-PPS losses / Ascendant+ pro lobbies)
                queue = shortlist.sort(["eternus_lobby", "top_pps"], descending=[True, True], nulls_last=True)
            # replays already parsed by a dry run are indexed by dlanalyze too; don't fetch them twice
            dry_ids = Sink(out / "dryrun/stage2").processed_ids() if (out / "dryrun/stage2").exists() else set()
            st = run_stage2(shortlist=queue, players=players, sink=sink, workers=args.workers,
                            max_demos=args.max_demos, ctx_factory=ctx_factory, retry_failed=args.retry_failed,
                            log=log, replay_interval=args.replay_interval, skip_ids=dry_ids,
                            extract_macro=args.extract_macro)
            tmp_dirs |= st.tmp_dirs
            parsed, failed = st.parsed, st.failed
    finally:
        sink.flush()
        compacted = sink.compact()
        leftovers = leftover_replays(tmp_dirs, [out])
        cleanup_tmp_dirs(tmp_dirs)

    if args.dry_run:
        print_dry_run(s2_root)
        validate_against_lake(s2_root, players, upgrade_ids)
    print_summary(out, s2_root, sink, players, shortlist, s1_stats, parsed, failed, leftovers, compacted, t0)
    return 1 if leftovers else 0


def _scan(root: Path, table: str) -> pl.DataFrame:
    files = sorted((root / table).rglob("*.parquet"))
    return pl.concat([pl.read_parquet(f) for f in files], how="vertical_relaxed") if files else pl.DataFrame()


def print_dry_run(s2_root: Path) -> None:
    with pl.Config(tbl_cols=14, tbl_width_chars=200, tbl_rows=6):
        for t in TABLES:
            df = _scan(s2_root, t)
            files = sorted((s2_root / t).rglob("*.parquet"))
            print(f"\n=== {t}: {df.height:,} rows | {len(files)} file(s) | "
                  f"{fmt_bytes(sum(f.stat().st_size for f in files))} | {[str(f.relative_to(s2_root)) for f in files]}")
            if df.height:
                print(df.head(5) if t != "combat_events" else pl.concat([df.filter(~pl.col("is_kill")).head(3),
                                                                           df.filter(pl.col("is_kill")).head(2)]))


def validate_against_lake(s2_root: Path, players: pl.DataFrame, upgrade_ids: dict[int, set[int]]) -> None:
    """Dry-run cross-check of demo-derived tables against Valve's match_player metadata."""
    m = _scan(s2_root, "matches")
    if m.is_empty():
        return
    mid, cv = int(m["match_id"][0]), int(m["client_version"][0])
    up = list(upgrade_ids.get(cv, set()))
    lake = (players.filter(pl.col("match_id") == mid).select("account_id", "net_worth", "items")
            .explode("items").unnest("items").filter(pl.col("item_id").is_in(up)))
    ev = _scan(s2_root, "item_events").filter(pl.col("match_id") == mid)
    cnt = lambda acts: int(ev["action"].is_in(acts).sum())  # noqa: E731
    sold = lake.filter((pl.col("sold_time_s") > 0) & ~pl.col("consumed"))
    rows = [
        ("acquisitions (lake rows vs demo buy+upgrade)", lake.height, cnt(["buy", "upgrade"])),
        ("sold (lake flags=0 vs demo sell)", sold.height, cnt(["sell"])),
        ("  + demo sell_derived (upgrade_ids diff)", "", cnt(["sell_derived"])),
        ("consumed (lake flags=1 vs demo consumed)", int(((lake["sold_time_s"] > 0) & lake["consumed"]).sum()),
         cnt(["consumed"])),
        ("  + demo consumed_derived", "", cnt(["consumed_derived"])),
    ]
    demo_sells = ev.filter(pl.col("action").is_in(["sell", "sell_derived"]))
    if sold.height and demo_sells.height:
        j = sold.join(demo_sells.select("account_id", "item_id", "t_sec"), on=["account_id", "item_id"])
        dt_ = (j["t_sec"] - j["sold_time_s"]).abs()
        rows.append(("sell time |demo - lake| median / max (s)", "", f"{dt_.median():.2f} / {dt_.max():.2f}"))
    st = _scan(s2_root, "state_1hz").filter(pl.col("match_id") == mid)
    last = st.sort("t_sec").group_by("account_id").agg(pl.col("net_worth").last().alias("demo_nw"))
    nw = last.join(players.filter(pl.col("match_id") == mid).select("account_id", "net_worth"), on="account_id")
    rel = ((nw["demo_nw"].cast(pl.Float64) - nw["net_worth"]) / nw["net_worth"]).abs()
    rows.append(("final net_worth |demo-lake|/lake  median / max", "", f"{rel.median():.4f} / {rel.max():.4f}"))
    print(f"\n=== validation vs Data Lake match_player (match {mid})")
    for k, a, b in rows:
        print(f"  {k:<48} lake={a!s:<6} demo={b}")


def print_summary(out, s2_root, sink: Sink, players, shortlist, s1_stats, parsed, failed, leftovers, compacted, t0):
    tb = sink.table_bytes()
    n_matches = len(sink.processed_ids())
    failed_all = sink.failed()
    s1_bytes = sum((out / f).stat().st_size for f in ("stage1_match_players.parquet", "stage1_shortlist.parquet")
                   if (out / f).exists())
    expired = failed.get("expired", 0)
    rows = [
        ("Stage 1 Eternus matches found", f"{players['match_id'].n_unique():,}"),
        ("  Eternus-lobby / with verified pro", f"{s1_stats.get('eternus_lobby_matches', '?')} / "
                                                 f"{s1_stats.get('matches_with_verified_pro', '?')}"),
        ("  player-match rows (wins+losses)", f"{players.height:,} (won={int(players['won'].sum()):,})"),
        ("Shortlist / with replay salt", f"{shortlist.height:,} / {int(shortlist['demo_url'].is_not_null().sum()):,}"),
        ("Demos parsed (this run)", f"{parsed}"),
        ("Demos failed (this run)", f"{sum(failed.values()) - expired} failed + {expired} expired  {failed or ''}"),
        ("Demos parsed (cumulative, this out-dir)", f"{n_matches:,}"),
        ("Failures logged (cumulative)", f"{failed_all.height:,}"),
        ("Stage 2 Parquet on disk", f"{fmt_bytes(sum(tb.values()))}  " + ", ".join(f"{t}={fmt_bytes(b)}" for t, b in tb.items())),
        ("Stage 1 Parquet on disk", fmt_bytes(s1_bytes)),
        ("Total Parquet on disk", fmt_bytes(sum(tb.values()) + s1_bytes)),
        ("Avg KB / parsed match (stage 2)", f"{(sum(tb.values()) / 1024 / n_matches):,.1f} KB" if n_matches else "n/a"),
        ("Partitions compacted this run", str(compacted)),
        ("Leftover .dem/.dem.bz2 files", f"{len(leftovers)} {'OK' if not leftovers else leftovers[:5]}"),
        ("Wall time", f"{time.time() - t0:,.0f}s"),
    ]
    w = max(len(k) for k, _ in rows)
    print("\n" + "=" * (w + 50))
    print(f"SUMMARY ({s2_root})")
    print("-" * (w + 50))
    for k, v in rows:
        print(f"{k:<{w}}  {v}")
    print("=" * (w + 50))
