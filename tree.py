"""Compile a hero's 3-Gate Build & Playstyle Decision Tree from the local data/analysis tables (Markdown).

  uv run tree.py --hero "Deadman Danny" [--pos all|core|utility] [--tier1-only] [--allies "Victor,Shiv"]
                 [--out data/analysis/reports/tree_deadman_danny.md]
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

from dlanalyze import config as C
from dlanalyze import io
from dlanalyze.decision_tree import TreeBuilder, TreeOpts, render


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--hero", required=True, help="hero name or id")
    p.add_argument("--pos", choices=["all", "core", "utility"], default="all",
                   help="farm-priority filter: core = Pos 1–3, utility = Pos 4–6 (team net-worth rank at 15 m)")
    p.add_argument("--tier1-only", action="store_true", help="badge ≥ 111 only (drop name-linked Tier-2 rows)")
    p.add_argument("--allies", default="", help="comma-separated teammates for ally-redundancy warnings")
    p.add_argument("--out", help="Markdown path (default data/analysis/reports/tree_<hero>[_<pos>].md)")
    p.add_argument("--quiet", action="store_true", help="do not print the tree to stdout")
    a = p.parse_args()
    hero = io.resolve_hero(a.hero)
    allies = [io.resolve_hero(x) for x in a.allies.split(",") if x.strip()]
    t = TreeBuilder(TreeOpts(hero=hero, pos=a.pos, tier1_only=a.tier1_only, allies=allies)).build()
    md = render(t)
    slug = re.sub(r"[^a-z0-9]+", "_", t["hero"].lower()).strip("_")
    out = Path(a.out) if a.out else C.ANALYSIS / "reports" / f"tree_{slug}{'' if a.pos == 'all' else '_' + a.pos}.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(md)
    if not a.quiet:
        print(md)
    print(f"[tree] wrote {out}", file=sys.stderr)


if __name__ == "__main__":
    main()
