# deadlock-collector

A data collection and analysis pipeline for high-rank Deadlock matches. It gathers Eternus-tier telemetry for the
current patch and uses it to study counter-item timing, playstyle shifts and engage/avoid decisions. Match data
comes from the public [Deadlock API](https://deadlock-api.com) Data Lake.

## Pipeline

| Stage | Purpose | Output |
|---|---|---|
| 0 — Discovery | Checks live schemas, endpoints and asset versions instead of relying on hard-coded assumptions | console report |
| 1 — Pushdown | Filters ranked 6v6 matches remotely with DuckDB range requests and scores each player's performance (PPS) | `data/stage1_*.parquet` |
| 2 — Replay sieve | Streams each replay into tmpfs, parses it once with `boon`, and keeps only a slim telemetry layer | `data/stage2/<table>/…` |
| Analysis | Builds an item taxonomy, threat profiles, an engagement quality score (EQS), buy attribution and a query decision map | `data/analysis/` |

Raw replay files are never kept on disk. Each run checks for leftover `.dem` files and fails if it finds any.

## Requirements

- Python 3.13 or 3.14
- [uv](https://docs.astral.sh/uv/)

## Usage

```bash
uv sync

# Collection
uv run collect.py discover                      # Stage 0
uv run collect.py --dry-run                     # Stage 1 plus one replay, with checks
uv run collect.py --max-demos 100 --workers 3   # full run (idempotent, resumable)
uv run collect.py prioritize --tier-a "Victor"  # reorder the Stage 2 queue around a hero pool

# Analysis
uv run analyze.py all                           # taxonomy → telemetry → EQS → attribution ingest
uv run analyze.py status                        # progress, ETA and attribution backlog

# Query
uv run query.py --hero Haze --enemies "Seven,Abrams,Lady Geist,Warden,Dynamo,Vindicta" \
    --lane Seven,Abrams --fed "Seven:Toxic Bullets+Unstoppable" --state even
```

Run any command with `--help` to see all of its options. By default, collection starts from the patch cutoff
`2026-11-30T15:23:00Z`; use `--since` or `--wide-patch` to change it.

## Notes

- The analysis layer makes no direct LLM API calls. The taxonomy and attribution steps write job files for Claude
  Code subagents to process. `analyze.py … --ingest` then validates the results and stores them.
- Manual taxonomy corrections live in `dlanalyze/taxonomy_overrides.json`.
- `docs/REFERENCE.md` documents the data model, metric definitions, validation rules and Stage 0 findings.
