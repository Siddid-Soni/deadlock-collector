"""Matchup decision map CLI. Example:
    uv run query.py --hero Haze --enemies "Seven,Abrams,Lash,Warden,Dynamo,Vindicta" --lane Seven,Abrams \\
        --fed Seven:Toxic Bullets+Unstoppable --state even
"""
from __future__ import annotations

import argparse
import json
import sys

from rich.console import Console
from rich.markup import escape
from rich.table import Table

from dlanalyze import config as C
from dlanalyze import io
from dlanalyze.decision import Engine, Query

LIGHT = {"GREEN": "[green]● ENGAGE[/]", "AMBER": "[yellow]● CAREFUL[/]", "RED": "[red]● AVOID[/]", None: "[dim]? n/a[/]"}
LEAN = {"GREEN": "[green]ENGAGE[/]", "RED": "[red]AVOID[/]"}
TLABEL = {"attributed": "[green]", "prior": "[dim]"}
TAG = {C.SRC_S2: "[cyan]\\[S2][/]", C.SRC_S1: "[magenta]\\[S1][/]"}


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--hero", required=True, help="your hero (name or id)")
    p.add_argument("--enemies", required=True, help="comma-separated enemy heroes")
    p.add_argument("--lane", default="", help="comma-separated lane opponents")
    p.add_argument("--fed", action="append", default=[], help="hero:item1+item2 (repeatable)")
    p.add_argument("--state", choices=["ahead", "even", "behind"], default="even")
    p.add_argument("--noob-mode", default=True, action=argparse.BooleanOptionalAction,
                   help="suggest passive substitutes for active items (default on)")
    p.add_argument("--k", type=int, default=20)
    p.add_argument("--min-matches", type=int, default=C.MIN_MATCHES_DEFAULT)
    p.add_argument("--json", action="store_true")
    return p.parse_args(argv)


def main(argv=None) -> int:
    a = parse(argv)
    hero = io.resolve_hero(a.hero)
    enemies = [io.resolve_hero(x) for x in a.enemies.split(",") if x.strip()]
    lane = [io.resolve_hero(x) for x in a.lane.split(",") if x.strip()]
    fed = {}
    for f in a.fed:
        h, _, items = f.partition(":")
        fed[io.resolve_hero(h)] = [io.resolve_item(i) for i in items.split("+") if i.strip()]
    for h in lane + list(fed):
        if h not in enemies:
            enemies.append(h)
    res = Engine().run(Query(hero=hero, enemies=enemies, lane=lane, fed=fed, state=a.state, noob_mode=a.noob_mode,
                             k=a.k, min_matches=a.min_matches))
    if a.json:
        print(json.dumps(res, indent=1, default=str))
        return 0
    render(res)
    return 0


def render(res: dict) -> None:
    con = Console() if sys.stdout.isatty() else Console(width=200)
    q, m = res["query"], res["meta"]
    fed = "; ".join(f"{h}: {' + '.join(v)}" for h, v in q["fed"].items()) or "-"
    con.rule(f"[bold]{q['hero']}[/] vs {', '.join(q['enemies'])}  |  lane {', '.join(q['lane']) or '-'}  |  fed {fed}  |  "
             f"state {q['state']}")
    pool = "[yellow]Tier-2 fallback ON[/] (name-linked leaderboard, badge<111 included)" if m["tier2_fallback"] \
        else "[green]Tier-1 strict (badge ≥ 111)[/]"
    con.print(f"Pool: {pool} · {m['pool_rows']} {q['hero']} rows ({m['tier1_rows']} T1, {m['tier1_high_sim']} with "
              f"Sim≥0.70) · neighbourhood {m['neighbourhood']} (mean Sim {m['nb_mean_sim']}, {m['nb_tier2']} T2, "
              f"{m['nb_with_telemetry']} with replay telemetry) · votes = Sim·EQS, win/loss ignored")

    t = Table(title="1 · Matchup receipts", show_lines=False, header_style="bold")
    for c in ("match", "pool", "badge", "Sim", "EQS", "state10", "enemies (*fed)", "lane", "counter buys"):
        t.add_column(c, overflow="fold")
    for r in res["receipts"][:12]:
        t.add_row(str(r["match_id"]), r["pool"], str(r["badge"]), f"{r['sim']:.2f}",
                  f"{r['eqs']:.2f}{'ʳ' if r['eqs_source'] == 'stage2' else ''}", r["state_10m"] or "-",
                  ", ".join(r["enemies"]), ", ".join(r["lane"]), "; ".join(r["counter_buys"]) or "-")
    con.print(t)
    con.print("[dim]ʳ = EQS from replay telemetry (else Stage 1 stats)[/]")

    t = Table(title=f"2 · Counter-item diff (Lift ≥ {C.LIFT_MIN})", header_style="bold")
    for c in ("item", "slot/T", "counters", "nb pick", "base", "Lift", "med min", "targets", "delayed core",
              "EQS gain", "noob drop-in (≤T, ±5m)", "late-game alt"):
        t.add_column(c, overflow="fold")
    for r in res["counter_items"][:12]:
        t.add_row(f"{r['item']}{'' if r['execution_tax'] == 'passive' else ' ⚡' if r['execution_tax'] == 'simple_active' else ' ⏱'}"
                  f"{' ʀ' if r['reactive'] else ''}",
                  f"{r['slot']}/{r['tier']}", ", ".join(b.replace('_', ' ') for b in r["counters"]),
                  f"{r['nb_pick']:.0%}", f"{r['base_pick']:.0%}", f"{r['lift']:.1f}×",
                  str(r["median_min"] or "-"),
                  f"{TLABEL.get(r['target_source'], '')}{escape(r['target_label'])}[/] {', '.join(r['targets'])}"
                  if r["targets"] else "-",
                  f"{r['delayed_core']} (+{r['delay_min']}m)" if r["delayed_core"] else "-",
                  f"{r['eqs_gain']:+.2f} ({r['eqs_gain_src']})" if r["eqs_gain"] is not None else "-",
                  "; ".join(r["substitutes"]) or "-", "; ".join(r.get("late_game_alts") or []) or "-")
    con.print(t)
    con.print("[dim]⚡ simple active · ⏱ timing-critical active · ʀ reactive counter · targets: \\[attr n=X] = mean "
              "probability over the X harness-agent pre-buy attributions of this item; Hero (score, present/X) = mean "
              "probability over only the buys whose match had that enemy (neighbourhood, else hero pool when the "
              "neighbourhood is thin; --json attributed_scope / attributed_target_detail), shown only with X ≥ "
              f"{C.ATTR_MIN_N}, present ≥ {C.ATTR_MIN_PRESENT} and score ≥ {C.ATTR_MIN_SCORE} (thinner ones stay in "
              f"--json) · \\[prior] = taxonomy bucket × "
              "enemy threat prior · drop-in = same/lower tier, bought "
              f"within ±{C.NOOB_MAX_BUY_GAP_MIN:g} min, lower execution tax, ≥{C.NOOB_GAIN_SHARE:.0%} of the EQS gain "
              "on the same population; late-game alts are higher-tier passives for the same threat (timing tradeoff)[/]")
    if res["delayed_core"]:
        con.print("Core items pushed back in this matchup: " + "; ".join(
            f"{d['item']} {d['base_med_min']}→{d['nb_med_min']} min" for d in res["delayed_core"]))

    t = Table(title="3 · Unusual play alerts", header_style="bold")
    for c in ("source", "item", "min", "trigger", "why", "note / delayed core"):
        t.add_column(c, overflow="fold")
    for r in res["unusual"]:
        t.add_row(r["source"], r["item"], str(r["minute"]), r["trigger"], r["why"],
                  " / ".join(x for x in (r["note"], r["delayed_core"]) if x) or "-")
    con.print(t if res["unusual"] else "[dim]3 · Unusual play alerts: none in this neighbourhood[/]")

    pm = res.get("playstyle_replay_nb") or {}
    rhdr = (f"spatial rows: {pm['n']} replayed high-EQS matches (Sim ≥ {pm['min_sim']}, top {pm['k']}, mean Sim "
            f"{pm['mean_sim'] if pm['mean_sim'] is not None else '-'}"
            f"{', Tier-2 fallback ' + str(pm['n_tier2']) + ' T2' if pm['tier2_fallback'] else ', Tier-1'})"
            if "n" in pm else "spatial rows: combined top-K")
    t = Table(title=f"4 · Playstyle shift (neighbourhood vs hero baseline)  —  spend/ability rows: combined top-"
                    f"{m['neighbourhood']} · {rhdr}", header_style="bold")
    for c in ("metric", "this matchup", "hero base", "Δ", "n", "scope"):
        t.add_column(c)
    for r in res["playstyle"]:
        t.add_row(r["metric"], str(r["nb"] if r["nb"] is not None else "-"), str(r["base"] if r["base"] is not None else "-"),
                  str(r["delta"] if r["delta"] is not None else "insufficient telemetry"), str(r["n_nb"]),
                  r.get("scope", "-"))
    con.print(t)

    base = res.get("engage_baseline") or {}
    bl = lambda k, lbl: (f"{lbl} Eng {base[k]['eng']:.0%} (n{base[k]['n_win']}) · trade {base[k]['trade_eff']:.2f} "
                         f"±{base[k]['sd']:.2f}, WTE {base[k]['wte']:.0%} (n{base[k]['n_fight']})"
                         if k in base else f"{lbl} n/a")
    t = Table(title=f"5 · Engage / Avoid  —  {q['hero']} high-EQS [S2] baseline: {bl('1v1', '1v1')}  |  "
                    f"{bl('group', 'Group')}", header_style="bold")
    for c in ("enemy", "[S2] 1v1", "[S2] Group  (2v1_adv + teamfight)", "[S1] overall EQS", "item-spike flips",
              "source"):
        t.add_column(escape(c), overflow="fold")

    def s2(c):
        if not c:
            return "-"
        if c.get("light") is None:
            return f"[dim]{TAG[C.SRC_S2]} {c['n_win']} windows < {C.S2_MIN_N}[/]"
        tag = f" [bold]{c['tag']}[/]" if c["tag"] else ""
        lean = c.get("leans")
        verdict = (f"{LIGHT['AMBER']} · leans {LEAN[lean]} [bold](low n)[/]" if lean else
                   f"{LIGHT[c['light']]}" + (" [dim](low n)[/]" if c.get("confidence") == "low" else ""))
        eng = f"Eng {c['eng']:.0%} ({c['eng_delta'] * 100:+.0f}pp, n{c['n_win']})"
        tr = (f"trade {c['trade_eff']:.2f} ({c['delta']:+.2f}, WTE {c['wte']:.0%}, n{c['n_fight']})"
              if c["trade_eff"] is not None else f"[dim]trade n{c['n_fight']} < {C.S2_MIN_N}[/]")
        return f"{TAG[C.SRC_S2]} {verdict}{tag} · {eng} · {tr}"

    for r in res["engage_avoid"]:
        o = r["overall"]
        flips = [f"{TAG[f['source']]} {f['text']}" for f in r["flips"]] + \
                [f"[dim]{TAG[f['source']]} {escape(f['text'])}[/]" for f in r.get("flips_suppressed", [])]
        t.add_row(r["enemy"] + (" [red](fed)[/]" if r["fed"] else ""), s2(r["1v1"]), s2(r["group"]),
                  f"{TAG[C.SRC_S1]} {LIGHT[o['light']]} {o['eqs_vs_enemy']} (n{o['n']})" if o else "-",
                  "; ".join(flips) or "-", r["source"])
    con.print(t)
    con.print(f"[dim]\\[S2] = replay telemetry for {q['hero']}'s high-EQS players (EQS ≥ {C.GOOD_EQS}), 1v1 vs Group "
              f"(2v1_adv + teamfight; 1v2_disadv excluded). Eng% = share of ALL proximity windows (walk-aways included) "
              f"where the pro dealt damage within 5 s; trade/WTE = every fight in a window, pro- OR enemy-initiated "
              f"(no first-hit bias). Both are compared with the baseline above in the same bucket; a shift counts when "
              f"|d| ≥ {C.S2_D}σ AND ≥ {C.S2_Z:g} SE. AVOID = loses trades, or walks away (low Eng%, trade not "
              f"better); CAREFUL selective = low Eng% but wins the fights it takes; ENGAGE = wins trades, or takes "
              f"more fights without trading worse. Full-confidence ENGAGE/AVOID needs n ≥ {C.S2_CONF_N} of the "
              f"verdict's own unit (fights for trade verdicts, windows for Eng% verdicts); {C.S2_MIN_N} ≤ n < "
              f"{C.S2_CONF_N} shows CAREFUL · leans X (low n) (--json confidence: low). WTE = survived 10 s and (kill or trade > 0.5). \\[S1] = "
              f"metadata-only EQS estimate (absolute 0.45/0.55 cutoffs). Flips need ≥{C.FLIP_MIN_S2} fights \\[S2] / "
              f"≥{C.FLIP_MIN_S1} matches \\[S1] per bucket, |Δ| ≥ {C.FLIP_MIN_DELTA} and a colour change.[/]")


if __name__ == "__main__":
    sys.exit(main())
