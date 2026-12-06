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
    p.add_argument("--allies", default="", help="comma-separated teammates (ally counter redundancy in Section 2)")
    p.add_argument("--ally-items", default="", help='teammates\' completed items, "Hero:Item+Item,Hero:Item"')
    p.add_argument("--zone", choices=["all", "open_map", "objective"], default="all",
                   help="Section 5 [S2] encounter scope by fight zone (default all, with an open-map bias check)")
    p.add_argument("--pos", default=None, help="farm-priority filter: core | utility | 1-6 (team net-worth rank at 15 m)")
    p.add_argument("--show-farming", action="store_true", help="print the full farming benchmark block")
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
    allies = [io.resolve_hero(x) for x in a.allies.split(",") if x.strip()]
    ally_items: dict[int, list[int]] = {}
    for f in (x for x in a.ally_items.split(",") if x.strip()):
        h, _, items = f.partition(":")
        hid = io.resolve_hero(h)
        ally_items.setdefault(hid, []).extend(io.resolve_item(i) for i in items.split("+") if i.strip())
        if hid not in allies:
            allies.append(hid)
    if a.pos and a.pos not in ("core", "utility") and not (a.pos.isdigit() and 1 <= int(a.pos) <= 6):
        raise SystemExit("--pos must be core, utility or 1-6")
    res = Engine().run(Query(hero=hero, enemies=enemies, lane=lane, fed=fed, state=a.state, noob_mode=a.noob_mode,
                             k=a.k, min_matches=a.min_matches, allies=allies, ally_items=ally_items, zone=a.zone,
                             pos=a.pos))
    if a.json:
        print(json.dumps(res, indent=1, default=str))
        return 0
    render(res, show_farming=a.show_farming)
    return 0


GUARD = {"helps_4.8k": "[green]✓ helps 4.8k[/]", "off_color_pre_4.8k": "[yellow]⚠ off-color pre-4.8k[/]"}


def _guard_cell(r: dict) -> str:
    parts = [GUARD[r["spike_flag"]]] if r.get("spike_flag") else []
    if r.get("active_cap_flag"):
        parts.append(f"[red]⚠ active #{r['actives_cum']} > 4[/]")
    if r.get("ally_redundancy"):
        parts.append("[yellow]⚠ ally: " + escape("; ".join(r["ally_redundancy"])) + "[/]")
    return " · ".join(parts) or "-"


def render(res: dict, show_farming: bool = False) -> None:
    con = Console() if sys.stdout.isatty() else Console(width=200)
    q, m = res["query"], res["meta"]
    fed = "; ".join(f"{h}: {' + '.join(v)}" for h, v in q["fed"].items()) or "-"
    extra = "".join(f"  |  {k} {v}" for k, v in (("allies", ", ".join(q.get("allies") or [])),
                                                ("zone", q.get("zone") if q.get("zone") != "all" else ""),
                                                ("pos", q.get("pos") or "")) if v)
    con.rule(f"[bold]{q['hero']}[/] vs {', '.join(q['enemies'])}  |  lane {', '.join(q['lane']) or '-'}  |  fed {fed}  |  "
             f"state {q['state']}{extra}")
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
              "EQS gain", "noob drop-in (≤T, ±5m)", "late-game alt", "4.8k / actives / ally"):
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
                  "; ".join(r["substitutes"]) or "-", "; ".join(r.get("late_game_alts") or []) or "-",
                  _guard_cell(r))
    con.print(t)
    g = res.get("shop_guardrails") or {}
    pr = g.get("primary_4800")
    if pr:
        j = (g.get("spike_jump") or {}).get(pr["category"])
        con.print(f"[bold]4.8k spike & 4-active guardrail:[/] primary category [bold]{pr['category']}[/] "
                  f"({pr['share']:.0%} of {pr['n']} {pr['scope']} players cross 4,800 there first, median "
                  f"{pr['median_min']} min{f'; bonus {j[0]:g}%→{j[1]:g}%' if j else ''}). Counters bought by "
                  f"{pr['median_min'] + 2:g} min: ✓ on-color adds to the spike, ⚠ off-color delays it. Core spine "
                  f"actives: {', '.join(g.get('core_actives') or []) or 'none'}"
                  + (f" · first Flex slot ≈{g['first_flex_min']} min (first 10th-slot buy)" if g.get("first_flex_min") else ""))
    for w in (g.get("warnings") or []) + (g.get("ally_warnings") or []):
        con.print(f"[red]⚠ {escape(w)}[/]")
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
    pos = res.get("pos_readout") or {}
    if pos.get("neighbourhood") and pos.get("hero_base"):
        a_, b_ = pos["neighbourhood"], pos["hero_base"]
        con.print(f"Pos (team net-worth rank at 15 m): this matchup [bold]Pos 1-3 Core {a_['core']:.0%} / Pos 4-6 Utility "
                  f"{a_['utility']:.0%}[/] (n{a_['n']}) vs hero baseline Core {b_['core']:.0%} / Utility "
                  f"{b_['utility']:.0%} (n{b_['n']}) · by Pos " + " ".join(f"{k}:{v:.0%}" for k, v in a_["by_pos"].items())
                  + (f" · filter --pos {pos['filter']}" if pos.get("filter") else ""))
    fm = res.get("farming")
    if fm:
        nw = fm["nw"]
        con.print(f"[dim]Farming ({fm['pos_bucket']}, {fm['n']} high-EQS replays): souls p50 @10m {nw[10][1]:,.0f} "
                  f"(p25–p75 {nw[10][0]:,.0f}–{nw[10][2]:,.0f}), @20m {nw[20][1]:,.0f} · longest idle streak p50/p75 "
                  f"{fm['idle_max_streak_s'][0]:.0f}/{fm['idle_max_streak_s'][1]:.0f} s · on-lane free time after 10m "
                  f"with 2+ teammates in 30 m: {fm['crowd30']['2+']:.0%} (45 m: {fm['crowd45']['2+']:.0%})[/]"
                  if nw.get(10) and nw[10][1] is not None and nw.get(20) and nw[20][1] is not None else
                  f"[dim]Farming: thin benchmark (n{fm['n']})[/]")
        if show_farming:
            t2 = Table(title="Farming benchmarks (p25 / p50 / p75)", header_style="bold")
            for c in ("metric", "p25", "p50", "p75"):
                t2.add_column(c)
            for m_, v in nw.items():
                t2.add_row(f"souls @ {m_} min", *[f"{x:,.0f}" if x is not None else "-" for x in v])
            t2.add_row("longest idle streak s", "-", *[str(x) for x in fm["idle_max_streak_s"]])
            t2.add_row("idle min 0–10", "-", *[str(x) for x in fm["idle_min_0_10"]])
            t2.add_row("idle min 10–20", "-", *[str(x) for x in fm["idle_min_10_20"]])
            for r_ in ("30", "45"):
                cw = fm[f"crowd{r_}"]
                t2.add_row(f"teammates in {r_} m (0/1/2+)", "-", " / ".join(f"{cw[k]:.0%}" if cw[k] is not None else "-"
                                                                       for k in ("0", "1", "2+")), "-")
            t2.add_row("expected trooper-soul share", "-", f"{fm['wave_share_30']:.0%}" if fm["wave_share_30"] else "-", "-")
            con.print(t2)

    base = res.get("engage_baseline") or {}
    bl = lambda k, lbl: (f"{lbl} Eng {base[k]['eng']:.0%} (n{base[k]['n_win']}) · trade {base[k]['trade_eff']:.2f} "
                         f"±{base[k]['sd']:.2f}, WTE {base[k]['wte']:.0%} (n{base[k]['n_fight']})"
                         if k in base else f"{lbl} n/a")
    t = Table(title=f"5 · Engage / Avoid  —  {q['hero']} high-EQS [S2] baseline: {bl('1v1', '1v1')}  |  "
                    f"{bl('group', 'Group')}", header_style="bold")
    for c in ("enemy", "[S2] 1v1", "[S2] Group  (2v1_adv + teamfight)", "[S1] overall EQS",
              "item-spike / ult-unlock flips", "zone check", "source"):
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
                  "; ".join(flips) or "-", escape("; ".join(r.get("zone_flags") or [])) or "[dim]ok[/]"
                  if r.get("zone_breakdown") is not None else "-", r["source"])
    con.print(t)
    cw = res.get("cooldown_wait") or {}
    if cw.get("rules"):
        con.print("[bold]Cooldown-wait rules[/] (high-EQS winning pro-initiated engages vs exposure):")
        for r_ in cw["rules"]:
            con.print(f"  [cyan]\\[S2][/] {escape(r_['text'])}  [dim](lift {r_['lift']}×, z {r_['z']}, trade post-cast "
                      f"{r_['trade_post_cast_engages']} vs other {r_['trade_other_engages']})[/]")
    else:
        weak = cw.get("candidates_below_threshold") or []
        con.print("[dim]Cooldown-wait rules: none clear n ≥ 10 winning engages, lift ≥ 1.5×, z ≥ 2, post-cast win "
                  "rate ≥ other engages + 5pp"
                  + (f" (closest: {weak[0]['enemy']} {weak[0]['ability']} {weak[0]['share_post_cast']:.0%} vs "
                     f"{weak[0]['exposure']:.0%}, n{weak[0]['winning_engages']})" if weak else "") + "[/]")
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
              f"≥{C.FLIP_MIN_S1} matches \\[S1] per bucket, |Δ| ≥ {C.FLIP_MIN_DELTA} and a colour change; pre-3.2k → post-ult "
              f"flips compare fights before 10:00 by whether the enemy had 3,200 souls (Boon 7 ultimate), ≥8 fights each "
              f"side. zone check = verdict recomputed without Walker / Unstable Rift windows (vs the same-scope "
              f"baseline); --zone open_map|objective restricts the whole section.[/]")
    render_pitfalls(con, res.get("failure_modes"), q["hero"])


def render_pitfalls(con, fm: dict | None, hero: str) -> None:
    """Section 6 · Pitfalls (Why Pros Tank Here): low-EQS (z ≤ −0.5) vs high-EQS (z ≥ +0.5) similar games."""
    if not fm:
        return
    th = fm["thresholds"]
    s2 = fm.get("stage2") or {}
    con.rule(f"[bold]6 · Pitfalls (Why Pros Tank Here)[/] — {fm['n_low']} similar low-EQS {hero} games (EQS ≤ "
             f"{th['low_eqs']}) vs {fm['n_high']} high-EQS (≥ {th['high_eqs']}); replayed {s2.get('n_low', 0)} vs "
             f"{s2.get('n_high', 0)}")
    if fm.get("suppressed"):
        con.print(f"[dim]suppressed: {fm['suppressed']}[/]")
        return
    for b in fm["bullets"]:
        con.print(f"  • {escape(b['text'])}")
    if not fm["bullets"]:
        con.print("  [dim]no failure signal clears its threshold (low-EQS games look like high-EQS ones on items, "
                  "spike timing and replayed behaviour)[/]")
    hl = fm.get("high_eqs_losses")
    lr = (f"loss rate low-EQS {fm['low_loss_rate']:.0%} vs high-EQS {fm['high_loss_rate']:.0%}"
          if fm.get("low_loss_rate") is not None and fm.get("high_loss_rate") is not None else "")
    con.print(f"[dim]{lr}" + (f" · high-EQS losses n{hl['n']}: {hl['team_diff_share']:.0%} team diff" if hl else "")
              + f" · signals need ≥ 5 low-EQS games; counter gap = reactive item ≥ 25% high-EQS pick that drops ≥ 15pp "
                f"or comes ≥ 4 m later; trap = ≥ 12pp more common in low-EQS games (n ≥ 4) · --json failure_modes[/]")


if __name__ == "__main__":
    sys.exit(main())
