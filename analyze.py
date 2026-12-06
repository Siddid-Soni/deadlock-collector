"""Analysis pipeline over the collector's Parquet (all outputs under data/analysis/, safe while Stage 2 runs).

LLM steps (item taxonomy, hero threat priors, buy attribution) never call an API: they export job files that
Claude Code harness subagents answer, then `ingest` validates the agents' JSON. Typical loop:

    uv run analyze.py taxonomy --export            # → data/analysis/jobs/taxonomy/<cv>/*.json  (agents answer)
    uv run analyze.py all                          # taxonomy ingest → items → telemetry → EQS → farming → attribution ingest
    uv run analyze.py attribute --estimate-cost
    uv run analyze.py attribute --export --limit 60 --escalate-unusual   # (agents answer)
    uv run analyze.py attribute --ingest
    uv run analyze.py jobs                         # pending job files + the one-line agent prompt for each
    uv run analyze.py status                       # collector progress/ETA, indexing + attribution backlog per hero
    uv run analyze.py validate                     # item-spend / zone / Boon / Pos / cooldown-wait validation report
    uv run analyze.py key-abilities                # re-derive key_abilities.json (ultimates + empirical CC)
    uv run analyze.py diagnose --match-id N --hero Shiv [--json] [--explain-export]   # loss / low-EQS autopsy
    uv run analyze.py diagnose --explain-ingest    # validate harness post-mortems → postmortems.parquet
"""
from __future__ import annotations

import argparse
import json
import sys
import time

from dlanalyze import attribution as A
from dlanalyze import config as C
from dlanalyze import diagnose as D
from dlanalyze import farming as F
from dlanalyze import gamedata as G
from dlanalyze import io
from dlanalyze import items_state as IS
from dlanalyze import report as R
from dlanalyze import scoring as S
from dlanalyze import taxonomy as T
from dlanalyze import telemetry as TL

AGENT_PROMPT = ('Read the job file {path}. Follow its "instructions" field exactly, using only the facts in the file. '
                'Write the JSON array to the file named in its "result_path" with the Write tool. Do not modify any '
                'other file. Reply with one line: the number of records written.')


def log(msg: str) -> None:
    print(f"{time.strftime('%H:%M:%S')} {msg}", flush=True)


def cmd_taxonomy(a) -> None:
    cv = a.cv or io.latest_cv()
    if a.export:
        paths = T.export_jobs(cv)
        log(f"[taxonomy] exported {len(paths)} job files for cv {cv} → {T.job_dir(cv)}")
        _print_jobs(paths, "haiku")
        return
    rep = T.run(cv, TL.empirical_hero_threats())
    log(f"[taxonomy] cv {cv}: {rep}")


def cmd_telemetry(a) -> None:
    log(f"[telemetry] {TL.run(rebuild=a.rebuild, log=log)}")


def cmd_score(a) -> None:
    S.run(log=log)


def cmd_items(a) -> None:
    IS.run(log=log)


def cmd_farming(a) -> None:
    F.run(log=log)


def cmd_diagnose(a) -> None:
    if a.explain_ingest:
        D.ingest_postmortems(log=log)
        return
    if a.match_id is None or not a.hero:
        raise SystemExit("diagnose needs --match-id and --hero (or --explain-ingest)")
    d = D.diagnose_match(a.match_id, io.resolve_hero(a.hero))
    if a.json:
        print(json.dumps(d, indent=1, default=str, ensure_ascii=False))
    else:
        D.render(d)
    if a.explain_export:
        p = D.export_postmortem(d, a.model)
        print(f"post-mortem job: {p}", file=sys.stderr)
        _print_jobs([p], a.model)


def cmd_validate(a) -> None:
    R.run(log=log)


def cmd_key_abilities(a) -> None:
    G.discover_key_abilities(write=not a.dry_run, log=log)


def cmd_attribute(a) -> None:
    heroes = [io.resolve_hero(h) for h in a.hero.split(",") if h.strip()] if a.hero else None
    c = A.candidates(include_tier2=not a.tier1_only, stage2_only=a.stage2_only, heroes=heroes)
    scope = ("Stage-2-only" if a.stage2_only else "Stage 1 + Stage 2") + (f", heroes {a.hero}" if heroes else "")
    if a.estimate_cost:
        est = A.estimate(c)
        log("[attribution] estimate " + json.dumps(est))
        print(f"  scope: {scope}; {est['stage2_matches_landed']} Stage 2 matches landed, "
              f"{est['packets_per_stage2_match']} packets per Stage 2 match")
        for m, pr in est["projection"].items():
            print(f"  projected at {m} Stage 2 replays: {pr['packets']:,} packets = {pr['agent_batches']:,} agent batches")
        print(f"  {est['candidates']:,} triggered buys ({est['tier1']:,} tier-1, {est['unusual']:,} unusual, "
              f"{est['with_telemetry']} with replay telemetry); packets ≈{est['packet_tokens_mean']} tokens "
              f"(range {est['packet_tokens_range']}).\n  Full pass = {est['agent_batches']:,} harness agent batches of "
              f"{C.AGENT_BATCH}, ≈{est['input_tokens'] / 1e6:.1f}M input + {est['output_tokens'] / 1e6:.1f}M output tokens "
              f"of subagent work. No API calls are made; use --limit to run a slice.")
    if a.hero_breakdown:
        hb = A.hero_breakdown(c)
        print(f"  unattributed {scope} packets per hero (open_unusual → Sonnet with --escalate-unusual, rest → Haiku):")
        _print_table(hb)
        print(f"  total unattributed {int(hb['unattributed'].sum()):,} = "
              f"{int(hb['sonnet_batches'].sum() + hb['haiku_batches'].sum()):,} batches if every hero is run separately")
    if a.export:
        paths = A.export(c, a.limit, a.escalate_unusual, a.haiku_model, a.sonnet_model, a.batch)
        log(f"[attribution] exported {len(paths)} job files → {A.JOB_DIR}")
        _print_jobs(paths, None)
    if a.ingest:
        A.ingest(log=log)


def _print_table(df) -> None:
    cols = df.columns
    rows = [[str(v) for v in r] for r in df.iter_rows()]
    wd = [max(len(c), *(len(r[i]) for r in rows)) if rows else len(c) for i, c in enumerate(cols)]
    print("  " + "  ".join(c.rjust(w) if i else c.ljust(w) for i, (c, w) in enumerate(zip(cols, wd))))
    for r in rows:
        print("  " + "  ".join(v.rjust(w) if i else v.ljust(w) for i, (v, w) in enumerate(zip(r, wd))))


LOG = C.DATA / "stage2_run.log"
UNIT = "dlcollect-stage2"


def _eta_clock(eta_s: float, now: float | None = None) -> str:
    """Finish time: 'HH:MM' today, 'Tue 20:33 (+1d)' on a later calendar day."""
    import datetime as dt
    t0 = dt.datetime.fromtimestamp(time.time() if now is None else now)
    t1 = t0 + dt.timedelta(seconds=eta_s)
    days = (t1.date() - t0.date()).days
    return t1.strftime("%H:%M") if days == 0 else f"{t1.strftime('%a %H:%M')} (+{days}d)"


def _dur(minutes: float) -> str:
    return f"{minutes:.0f} min" if minutes < 90 else f"{minutes / 60:.1f} h"


def collector_progress(log_path=LOG) -> dict:
    """Parse the most recent run in data/stage2_run.log: replays done (incl. those skipped as already processed),
    failures, rate and ETA. Read-only; never touches the running unit."""
    import re
    import subprocess
    out = {"unit": UNIT}
    try:
        out["unit_state"] = subprocess.run(["systemctl", "--user", "is-active", UNIT], capture_output=True,
                                           text=True, timeout=5).stdout.strip() or "unknown"
    except (OSError, subprocess.SubprocessError):
        out["unit_state"] = "unknown"
    if not log_path.exists():
        return out
    lines = log_path.read_text(errors="replace").splitlines()
    start = max((i for i, l in enumerate(lines) if "replays queued" in l), default=None)
    if start is None:
        return out
    m = re.search(r"\[stage2\] (\d+) replays queued \(skipping (\d+)", lines[start])
    queued, skipped = int(m.group(1)), int(m.group(2))
    run = lines[start + 1:]
    ok = sum(" [stage2] ok " in l for l in run)
    fail = sum(" [stage2] FAIL " in l for l in run)
    prog = [re.search(r"\[(\d+)/(\d+), (\d+)s elapsed\]", l) for l in run]
    prog = [p for p in prog if p]
    out |= {"queued": queued, "skipped_already_done": skipped, "attempted": ok + fail, "parsed": ok, "failed": fail,
            "replays_total": queued + skipped, "replays_done": skipped + ok, "last_line": run[-1][:90] if run else ""}
    if prog:
        att, tot, el = (int(x) for x in prog[-1].groups())
        out["elapsed_min"] = round(el / 60, 1)
        if att and att < tot and out["unit_state"] == "active":
            eta = el / att * (tot - att)
            out["eta_min"] = round(eta / 60)
            out["eta_clock"] = _eta_clock(eta)
    return out


def cmd_status(a) -> None:
    """Post-download summary: collector progress, what analysis has indexed, and the attribution backlog per hero."""
    import polars as pl
    cp = collector_progress()
    print(f"collector  {cp['unit']}: {cp['unit_state']}", end="")
    if "replays_total" in cp:
        print(f" · {cp['replays_done']}/{cp['replays_total']} replays done ({cp['skipped_already_done']} from earlier "
              f"runs + {cp['parsed']} parsed this run, {cp['failed']} failed) · {cp.get('elapsed_min', 0)} min elapsed"
              + (f" · ETA ≈{_dur(cp['eta_min'])} (~{cp['eta_clock']})" if "eta_min" in cp else ""))
    else:
        print()
    landed = io.stage2_match_ids()
    tp = C.ANALYSIS / "enemy_threat_profiles.parquet"
    indexed = set(pl.read_parquet(tp, columns=["match_id"])["match_id"].to_list()) if tp.exists() else set()
    print(f"stage 2    {len(landed)} matches committed to data/stage2 (collector flushes every --flush-every replays) · "
          f"{len(indexed & landed)} indexed by telemetry"
          + (f" · {len(landed - indexed)} NEW → run `uv run analyze.py all`" if landed - indexed else " · up to date"))
    pend = [p for p in A.JOB_DIR.glob("attr_*.json") if not (A.JOB_DIR / "results" / p.name).exists()]
    print(f"attribution {len(A._done_keys())} buys ingested · {len(pend)} exported job files awaiting agents"
          + (" (see `uv run analyze.py jobs`)" if pend else ""))
    if (C.ANALYSIS / "player_eqs.parquet").exists() and not a.no_heroes:
        hb = A.hero_breakdown(A.candidates(stage2_only=True))
        print(f"  unattributed Stage-2 packets by hero (top {a.top}; full list: attribute --estimate-cost --hero-breakdown):")
        _print_table(hb.head(a.top))
    print("next: uv run analyze.py all → attribute --estimate-cost --stage2-only --hero-breakdown → "
          "attribute --export --stage2-only --hero \"<pool>\" --escalate-unusual → agents → attribute --ingest")


def _print_jobs(paths, model) -> None:
    for p in paths:
        m = model or json.loads(p.read_text()).get("model", "haiku")
        print(f"  [{m}] {AGENT_PROMPT.format(path=p.resolve())}")


def cmd_jobs(a) -> None:
    pend = []
    for p in sorted(C.JOBS.rglob("*.json")):
        if p.parent.name == "results":
            continue
        if not (p.parent / "results" / p.name).exists():
            pend.append(p)
    log(f"{len(pend)} job files awaiting harness agents")
    _print_jobs(pend, None)


def cmd_all(a) -> None:
    cv = a.cv or io.latest_cv()
    if not (C.ANALYSIS / "item_taxonomy.json").exists():
        log(f"[taxonomy] cv {cv}: {T.run(cv)}")
    cmd_items(a)
    cmd_telemetry(a)
    log(f"[taxonomy] cv {cv} (hero priors blended with telemetry): {T.run(cv, TL.empirical_hero_threats())}")
    cmd_score(a)
    cmd_farming(a)
    D.build(log=log)
    if any(A.JOB_DIR.glob("attr_*.json")):
        A.ingest(log=log)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("taxonomy", help="export taxonomy jobs or ingest agent results")
    t.add_argument("--cv", type=int)
    t.add_argument("--export", action="store_true")
    t.set_defaults(fn=cmd_taxonomy)
    t = sub.add_parser("telemetry", help="threat profiles, playstyle, encounters (incremental)")
    t.add_argument("--rebuild", "--force-telemetry", dest="rebuild", action="store_true")
    t.set_defaults(fn=cmd_telemetry)
    sub.add_parser("score", help="player_eqs.parquet").set_defaults(fn=cmd_score)
    sub.add_parser("items", help="item_spend.parquet + spike_timing.parquet (W/V/S spend, 4.8k, actives)").set_defaults(
        fn=cmd_items)
    sub.add_parser("farming", help="farming_benchmarks.parquet (soul pace, dead time, wave crowding)").set_defaults(
        fn=cmd_farming)
    sub.add_parser("validate", help="validation report for items / zones / Boon / Pos / cooldown-wait").set_defaults(
        fn=cmd_validate)
    t = sub.add_parser("diagnose", help="single-match loss / low-EQS autopsy (+ grounded post-mortem jobs)")
    t.add_argument("--match-id", type=int)
    t.add_argument("--hero")
    t.add_argument("--json", action="store_true")
    t.add_argument("--explain-export", action="store_true", help="write a Post-Mortem Evidence Packet job")
    t.add_argument("--explain-ingest", action="store_true", help="validate + store harness post-mortem results")
    t.add_argument("--model", default="sonnet", help="harness model label for the post-mortem job")
    t.set_defaults(fn=cmd_diagnose)
    sub.add_parser("diagnose-build", help="deaths.parquet + diag_players.parquet").set_defaults(
        fn=lambda a: D.build(log=log))
    t = sub.add_parser("key-abilities", help="re-derive dlanalyze/key_abilities.json from landed replays")
    t.add_argument("--dry-run", action="store_true")
    t.set_defaults(fn=cmd_key_abilities)
    t = sub.add_parser("attribute", help="buy attribution via harness agents")
    t.add_argument("--estimate-cost", action="store_true")
    t.add_argument("--export", action="store_true")
    t.add_argument("--ingest", action="store_true")
    t.add_argument("--limit", type=int, help="max new packets to export (highest priority first)")
    t.add_argument("--batch", type=int, default=C.AGENT_BATCH, help="packets per harness agent job")
    t.add_argument("--haiku-model", default="haiku", help="harness model label for routine packets")
    t.add_argument("--sonnet-model", default="sonnet", help="harness model label for escalated packets")
    t.add_argument("--escalate-unusual", action="store_true", help="route unusual-for-hero buys to --sonnet-model")
    t.add_argument("--tier1-only", action="store_true")
    t.add_argument("--stage2-only", dest="stage2_only", action="store_true", default=True,
                   help="only buys from matches with replay telemetry (default)")
    t.add_argument("--include-stage1", dest="stage2_only", action="store_false",
                   help="also attribute Stage-1-only buys (no incoming-damage/CC/trade evidence)")
    t.add_argument("--hero", help="comma-separated hero names/ids to restrict attribution to")
    t.add_argument("--hero-breakdown", action="store_true",
                   help="per-hero table of unattributed packets and the batches each hero needs")
    t.set_defaults(fn=cmd_attribute)
    t = sub.add_parser("status", help="collector progress/ETA, indexed matches, attribution backlog per hero")
    t.add_argument("--top", type=int, default=15, help="heroes to list")
    t.add_argument("--no-heroes", action="store_true", help="skip the per-hero backlog table (faster)")
    t.set_defaults(fn=cmd_status)
    sub.add_parser("jobs", help="list job files without results").set_defaults(fn=cmd_jobs)
    t = sub.add_parser("all", help="taxonomy ingest → items → telemetry → EQS → farming → deaths → attribution ingest")
    t.add_argument("--cv", type=int)
    t.add_argument("--rebuild", "--force-telemetry", dest="rebuild", action="store_true",
                   help="drop the telemetry cache and recompute every landed Stage 2 match")
    t.set_defaults(fn=cmd_all)
    a = p.parse_args(argv)
    C.ensure_dirs()
    a.fn(a)
    return 0


if __name__ == "__main__":
    sys.exit(main())
