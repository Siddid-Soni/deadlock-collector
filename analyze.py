"""Analysis pipeline over the collector's Parquet (all outputs under data/analysis/, safe while Stage 2 runs).

LLM steps (item taxonomy, hero threat priors, buy attribution) never call an API: they export job files that
Claude Code harness subagents answer, then `ingest` validates the agents' JSON. Typical loop:

    uv run analyze.py taxonomy --export            # → data/analysis/jobs/taxonomy/<cv>/*.json  (agents answer)
    uv run analyze.py all                          # taxonomy ingest → telemetry → EQS → attribution ingest
    uv run analyze.py attribute --estimate-cost
    uv run analyze.py attribute --export --limit 60 --escalate-unusual   # (agents answer)
    uv run analyze.py attribute --ingest
    uv run analyze.py jobs                         # pending job files + the one-line agent prompt for each
"""
from __future__ import annotations

import argparse
import json
import sys
import time

from dlanalyze import attribution as A
from dlanalyze import config as C
from dlanalyze import io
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
    if a.export:
        paths = A.export(c, a.limit, a.escalate_unusual, a.haiku_model, a.sonnet_model, a.batch)
        log(f"[attribution] exported {len(paths)} job files → {A.JOB_DIR}")
        _print_jobs(paths, None)
    if a.ingest:
        A.ingest(log=log)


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
    cmd_telemetry(a)
    log(f"[taxonomy] cv {cv} (hero priors blended with telemetry): {T.run(cv, TL.empirical_hero_threats())}")
    cmd_score(a)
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
    t.set_defaults(fn=cmd_attribute)
    sub.add_parser("jobs", help="list job files without results").set_defaults(fn=cmd_jobs)
    t = sub.add_parser("all", help="taxonomy ingest → telemetry → EQS → attribution ingest")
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
