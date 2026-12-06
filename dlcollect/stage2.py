"""Stage 2: stream each replay into tmpfs, parse once with boon, keep only the slim layer.

Raw replay bytes never persist: the HTTP body is decompressed on the fly (Valve currently
serves Zstandard under the `.dem.bz2` name; bzip2 and raw PBDEMS2 are also handled), the
`.dem` lives in /dev/shm only while boon reads it, and both `<id>.dem.bz2` and `<id>.dem`
are unlinked in a `finally` block.
"""

from __future__ import annotations

import bz2
import importlib.metadata
import os
import shutil
import tempfile
import threading
import time
import warnings
from collections.abc import Callable
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from pathlib import Path

import httpx
import numpy as np
import polars as pl
import zstandard

import boon

from .config import STEAM64_BASE
from .http import HTTPFail, PoliteClient
from .sink import Sink

BOON_VERSION = importlib.metadata.version("boon-deadlock")
warnings.filterwarnings("ignore", message="Sortedness of columns cannot be checked")
EVENT_DATASETS = ("kills", "damage", "item_purchases", "active_modifiers", "ability_upgrades")
# opt-in (`--extract-macro`): boon 0.19 datasets for macro / economy analysis. Never loaded on default runs, so the
# five core tables above stay byte-for-byte schema-identical for active and resumed collections.
MACRO_DATASETS = ("objectives", "mid_boss", "urn", "rift", "flex_slots", "sinners_sacrifice")
MACRO_TICK_COLS = ("souls", "spent_souls", "boon_count", "level", "has_ultimate_trained", "ultimate_cooldown_start",
                   "ultimate_cooldown_end", "in_regen_zone", "in_item_shop", "has_rejuvenator", "barrier")

SCHEMAS: dict[str, dict[str, pl.DataType]] = {
    "matches": {
        "match_id": pl.UInt64, "start_time": pl.Datetime("us", "UTC"), "client_version": pl.UInt32,
        "avg_rank": pl.UInt8, "duration_s": pl.UInt32, "winning_team": pl.UInt8, "boon_version": pl.String,
    },
    "item_events": {
        "match_id": pl.UInt64, "account_id": pl.UInt32, "hero_id": pl.UInt8, "team": pl.UInt8,
        "t_sec": pl.Float32, "item_id": pl.UInt32, "action": pl.String, "net_worth": pl.UInt32,
    },
    "combat_events": {
        "match_id": pl.UInt64, "t_sec": pl.Float32, "attacker_id": pl.UInt32, "victim_id": pl.UInt32,
        "dmg": pl.Int32, "dmg_type": pl.Int8, "ability_id": pl.UInt32, "is_kill": pl.Boolean,
    },
    "state_1hz": {
        "match_id": pl.UInt64, "t_sec": pl.UInt16, "account_id": pl.UInt32, "hero_id": pl.UInt8, "team": pl.UInt8,
        "x": pl.Int16, "y": pl.Int16, "z": pl.Int16, "yaw": pl.Int16, "hp_pct": pl.UInt8, "alive": pl.Boolean,
        "enemy_visible": pl.Boolean, "active_mod_flags": pl.UInt64, "net_worth": pl.UInt32,
    },
    "ability_events": {
        "match_id": pl.UInt64, "account_id": pl.UInt32, "hero_id": pl.UInt8, "t_sec": pl.Float32,
        "ability_id": pl.UInt32, "level": pl.UInt8,
    },
}


MACRO_SCHEMAS: dict[str, dict[str, pl.DataType]] = {
    # summary()["gold_sources"]: cumulative souls per player × post-match snapshot × source (troopers, haunts /
    # neutrals, crates / breakables, boss, urn, kills, …), as recorded by the game. Do not sum across snapshots.
    "soul_events": {
        "match_id": pl.UInt64, "t_sec": pl.Float32, "account_id": pl.UInt32, "hero_id": pl.UInt8,
        "source_id": pl.Int32, "source_name": pl.String, "gold": pl.Int64, "gold_orbs": pl.Int64, "kills": pl.Int64,
        "damage": pl.Int64,
    },
    # walker / barracks / shrine / patron / mid_boss destruction + patron phase changes, mid-boss lifecycle
    # (Rejuvenator), Soul Urn, Unstable Rift, Flex-slot unlocks, Sinner's Sacrifice spawn/reset/payout
    "objective_events": {
        "match_id": pl.UInt64, "t_sec": pl.Float32, "source": pl.String, "event": pl.String, "team": pl.Int8,
        "lane": pl.Int8, "hero_id": pl.UInt8, "account_id": pl.UInt32, "x": pl.Float32, "y": pl.Float32,
        "z": pl.Float32, "value": pl.Float64, "detail": pl.String,
    },
    # per-second extras from player_ticks (unspent souls, Boon count, ult cooldown in engine time, regen zone …)
    "player_macro_1hz": {
        "match_id": pl.UInt64, "t_sec": pl.UInt16, "account_id": pl.UInt32, "souls": pl.Int32, "spent_souls": pl.Int32,
        "boon_count": pl.Int16, "level": pl.Int16, "has_ultimate_trained": pl.Boolean,
        "ultimate_cooldown_start": pl.Float32, "ultimate_cooldown_end": pl.Float32, "in_regen_zone": pl.Boolean,
        "in_item_shop": pl.Boolean, "has_rejuvenator": pl.Boolean, "barrier": pl.Float32,
    },
}


class StageError(Exception):
    def __init__(self, error_type: str, message: str = "", http_status: int | None = None, retryable: bool = False):
        super().__init__(f"{error_type}: {message}")
        self.error_type, self.message, self.http_status, self.retryable = error_type, message, http_status, retryable


# --------------------------------------------------------------------------- download
class _Decoder:
    """Streaming decompressor chosen from the first bytes of the body."""

    def __init__(self, head: bytes):
        if head.startswith(b"\x28\xb5\x2f\xfd"):
            self.kind = "zstd"
            self._z = zstandard.ZstdDecompressor().decompressobj(read_across_frames=True)
        elif head.startswith(b"BZh"):
            self.kind, self._b = "bz2", bz2.BZ2Decompressor()
        elif head.startswith(b"PBDEMS2"):
            self.kind = "raw"
        else:
            raise StageError("decompress", f"unknown replay format, magic={head[:8]!r}")

    def feed(self, data: bytes) -> bytes:
        if self.kind == "zstd":
            return self._z.decompress(data)
        if self.kind == "raw":
            return data
        out = []
        while data:  # multi-stream bzip2 (pbzip2-style)
            if self._b.eof:
                data, self._b = self._b.unused_data + data, bz2.BZ2Decompressor()
            out.append(self._b.decompress(data))
            data = self._b.unused_data if self._b.eof else b""
        return b"".join(out)

    def finish(self) -> bytes:
        if self.kind == "zstd":
            return self._z.flush()
        if self.kind == "bz2" and not self._b.eof:
            raise StageError("decompress", "truncated bzip2 stream", retryable=True)
        return b""


def pick_tmp_dir(need_bytes: int, shm_dir: Path | None, disk_dir: Path) -> Path:
    if shm_dir is not None:
        try:
            if shutil.disk_usage(shm_dir).free > need_bytes + (512 << 20):
                return shm_dir
        except OSError:
            pass
    return disk_dir


def download_demo(client: PoliteClient, url: str, match_id: int, shm_dir: Path | None, disk_dir: Path,
                  touched: set[Path], attempts: int = 3) -> Path:
    last: Exception | None = None
    for attempt in range(attempts):
        try:
            with client.stream(url) as r:
                size = int(r.headers.get("content-length") or 0)
                tmp = pick_tmp_dir(int(size * 1.6) or (600 << 20), shm_dir, disk_dir)
                touched.add(tmp)
                dem = tmp / f"{match_id}.dem"
                dec: _Decoder | None = None
                head, got = b"", 0
                with open(dem, "wb") as out:
                    for chunk in r.iter_bytes(1 << 20):
                        got += len(chunk)
                        if dec is None:
                            head += chunk
                            if len(head) < 8:
                                continue
                            dec, chunk = _Decoder(head), head
                        out.write(dec.feed(chunk))
                    if dec is None:
                        raise StageError("decompress", "empty body", retryable=True)
                    out.write(dec.finish())
                if size and got != size:
                    raise StageError("network", f"short read {got}/{size}", retryable=True)
                return dem
        except HTTPFail as e:
            if e.status in (403, 404, 410):
                raise StageError("expired", f"replay not available ({e.status})", e.status) from e
            raise StageError("http_error", str(e), e.status, retryable=True) from e
        except (httpx.TransportError, httpx.TimeoutException, zstandard.ZstdError, OSError, EOFError) as e:
            last = e
        except StageError as e:
            if not e.retryable:
                raise
            last = e
        time.sleep(min(60, 5 * 2**attempt))
    raise StageError("network", repr(last), retryable=True)


# --------------------------------------------------------------------------- extraction
@dataclass
class MatchContext:
    match_id: int
    start_time: object
    client_version: int
    avg_rank: int | None
    duration_s: int
    winning_team: int | None
    team_by_account: dict[int, int]
    flag_map: dict[int, int]
    upgrade_item_ids: set[int] | None
    data_version: str | None


def _clock(demo) -> tuple[np.ndarray, int, int, int]:
    rate, total = demo.tick_rate, demo.total_ticks
    gs = demo.game_start_tick or 0
    go = demo.game_over_tick or total
    secs = np.empty(total + 2, dtype=np.float64)
    for t in range(total + 2):
        s = demo.tick_to_match_seconds(t)
        secs[t] = s if s is not None else (t - gs) / rate
    return secs, rate, gs, min(go, total)


def _sec(secs: np.ndarray, ticks: pl.Series) -> np.ndarray:
    return secs[np.clip(ticks.to_numpy(), 0, len(secs) - 1)]


def extract(demo, ctx: MatchContext, macro: bool = False) -> dict[str, pl.DataFrame]:
    mid = demo.match_id
    if mid is not None and int(mid) != ctx.match_id:
        raise StageError("extract", f"demo match_id {mid} != expected {ctx.match_id}")
    players = demo.players
    if players.height != 12:
        raise StageError("extract", f"expected 12 players, got {players.height}")
    accounts = (players["steam_id"].cast(pl.Int64) - STEAM64_BASE).to_list()
    heroes = players["hero_id"].to_list()
    hero_to_acc = dict(zip(heroes, accounts))
    hero_to_team = {
        h: ctx.team_by_account.get(a, tn - 2) for h, a, tn in zip(heroes, accounts, players["team_num"].to_list())
    }
    secs, rate, gs, go = _clock(demo)

    # one sample per match-clock second (pause-aware)
    window = secs[gs: go + 1]
    idx = np.nonzero(np.isfinite(window) & (window >= 0))[0]
    ks, first = np.unique(np.floor(window[idx]).astype(np.int64), return_index=True)
    grid = pl.DataFrame({"tick": (gs + idx[first]).astype(np.int32), "t_sec": ks.astype(np.int32)})

    demo.load(*EVENT_DATASETS)
    try:
        ip = demo.get_item_purchases(data_version=ctx.data_version) if ctx.data_version else demo.item_purchases
    except Exception:
        ip = demo.item_purchases

    snap_ticks = sorted(set(grid["tick"].to_list()) | set(ip["tick"].clip(0, demo.total_ticks).to_list()))
    snap = demo.snapshots("player_ticks", ticks=snap_ticks).select(
        "tick", "hero_id", "x", "y", "z", "yaw", "health", "max_health", "is_alive", "gold_net_worth", "upgrade_ids"
    ).with_columns(pl.col("hero_id").cast(pl.Int64))
    hmap = lambda col, m, dt: pl.col(col).replace_strict(m, default=None, return_dtype=dt)  # noqa: E731
    tsec = lambda col: pl.col(col).map_batches(lambda t: pl.Series(_sec(secs, t)), return_dtype=pl.Float64)  # noqa: E731

    # ---- state_1hz
    mm = demo.enemy_minimap_ticks(ticks=grid["tick"].to_list())
    vis = (
        mm.filter(pl.col("observer_team") != pl.col("target_team"))
        .group_by("tick", pl.col("target_hero_id").alias("hero_id"))
        .agg(pl.col("visible_on_map").any().alias("enemy_visible"))
    )
    flags = _mod_flags(demo.active_modifiers, ctx.flag_map, secs, rate, go)
    i16 = lambda c: pl.col(c).round(0).clip(-32768, 32767)  # noqa: E731
    # full 12 x T grid: boon skips pawns it cannot find (mostly dead players) -> alive=False, nulls
    roster = pl.DataFrame({"hero_id": heroes}, schema={"hero_id": pl.Int64})
    state = (
        grid.join(roster, how="cross")
        .join(snap.drop("upgrade_ids"), on=["tick", "hero_id"], how="left")
        .join(vis, on=["tick", "hero_id"], how="left")
        .join(flags, on=["hero_id", "t_sec"], how="left")
        .with_columns(
            match_id=pl.lit(ctx.match_id),
            account_id=hmap("hero_id", hero_to_acc, pl.Int64),
            team=hmap("hero_id", hero_to_team, pl.Int64),
            x=i16("x"), y=i16("y"), z=i16("z"),
            yaw=(pl.col("yaw") % 360).round(0) % 360,
            hp_pct=pl.when(pl.col("max_health") > 0)
            .then((pl.col("health") * 100.0 / pl.col("max_health")).clip(0, 100).round(0))
            .otherwise(None),
            alive=pl.col("is_alive").fill_null(False),
            active_mod_flags=pl.col("active_mod_flags").fill_null(0),
        )
        # souls are on the controller, so carry the last sampled value through pawn-less (dead) seconds
        .sort("hero_id", "t_sec")
        .with_columns(net_worth=pl.col("gold_net_worth").forward_fill().over("hero_id"))
    )

    # ---- item_events
    comps = (
        ip.filter(pl.col("change") == "purchased")
        .select("hero_id", "tick", pl.col("upgraded_from_ability_ids").alias("ability_id"))
        .explode("ability_id").drop_nulls().unique().with_columns(consumed=pl.lit(True))
    )
    ip = ip.with_columns(pl.col("hero_id").cast(pl.Int64))
    comps = comps.with_columns(pl.col("hero_id").cast(pl.Int64))
    items = (
        ip.join(comps, on=["hero_id", "tick", "ability_id"], how="left")
        .with_columns(
            action=pl.when((pl.col("change") == "purchased") & (pl.col("upgraded_from_ability_ids").list.len() > 0))
            .then(pl.lit("upgrade"))
            .when(pl.col("change") == "purchased").then(pl.lit("buy"))
            .when(pl.col("change") == "upgraded").then(pl.lit("upgrade"))
            .when((pl.col("change") == "sold") & pl.col("consumed").fill_null(False)).then(pl.lit("consumed"))
            .when(pl.col("change") == "sold").then(pl.lit("sell"))
            .when(pl.col("change") == "swapped").then(pl.lit("swap"))
            .otherwise(None)
        )
        .filter(pl.col("action").is_not_null())
    )
    if ctx.upgrade_item_ids:
        items = items.filter(pl.col("ability_id").is_in(list(ctx.upgrade_item_ids)))
    derived, diag = _reconcile_inventory(snap.join(grid.select("tick"), on="tick", how="semi"), items, comps,
                                         ctx.upgrade_item_ids, tol_ticks=3 * rate)
    items = pl.concat([items.select("tick", "hero_id", "ability_id", "action"), derived], how="vertical_relaxed")
    items = (
        # exact-tick snapshot; as-of backward covers purchases made while the pawn is absent (dead)
        items.sort("tick").join_asof(
            snap.select("tick", pl.col("hero_id").cast(pl.Int64), "gold_net_worth").sort("tick"),
            on="tick", by="hero_id", strategy="backward",
        )
        .with_columns(
            match_id=pl.lit(ctx.match_id),
            account_id=hmap("hero_id", hero_to_acc, pl.Int64),
            team=hmap("hero_id", hero_to_team, pl.Int64),
            t_sec=tsec("tick"),
            item_id=pl.col("ability_id"),
            net_worth=pl.col("gold_net_worth"),
        )
    )

    # ---- combat_events (hero -> hero damage, plus kills)
    dmg = demo.damage.filter(
        (pl.col("attacker_hero_id") > 0) & (pl.col("victim_hero_id") > 0)
        & (pl.col("attacker_hero_id") != pl.col("victim_hero_id"))
    )
    dmg = dmg.with_columns(
        t_sec=tsec("tick"),
        attacker_id=hmap("attacker_hero_id", hero_to_acc, pl.Int64),
        victim_id=hmap("victim_hero_id", hero_to_acc, pl.Int64),
        dmg=pl.col("damage"),
        dmg_type=pl.col("citadel_type"),
        ability_id=pl.when(pl.col("ability_id") > 0).then(pl.col("ability_id")),
        is_kill=pl.lit(False),
    )
    kills = demo.kills
    kills = kills.with_columns(
        t_sec=tsec("tick"),
        attacker_id=hmap("attacker_hero_id", hero_to_acc, pl.Int64),
        victim_id=hmap("victim_hero_id", hero_to_acc, pl.Int64),
        dmg=pl.lit(None, pl.Int32), dmg_type=pl.lit(None, pl.Int8), ability_id=pl.lit(None, pl.UInt32),
        is_kill=pl.lit(True),
    )
    cols = [c for c in SCHEMAS["combat_events"] if c != "match_id"]
    combat = pl.concat([dmg.select(cols), kills.select(cols)], how="vertical_relaxed").with_columns(
        match_id=pl.lit(ctx.match_id)
    )

    # ---- ability_events (ability point spending). boon 0.19 emits tier 0..2 despite documenting 1..3;
    # normalise to level 1..3 (1 = first upgrade point) and stay correct if boon switches to 1-based.
    au = demo.ability_upgrades
    offset = 1 if au.height and au["tier"].min() == 0 else 0
    abilities = au.with_columns(
        match_id=pl.lit(ctx.match_id),
        account_id=hmap("hero_id", hero_to_acc, pl.Int64),
        t_sec=tsec("tick"),
        level=pl.col("tier") + offset,
    )

    matches = pl.DataFrame([{
        "match_id": ctx.match_id, "start_time": ctx.start_time, "client_version": ctx.client_version,
        "avg_rank": ctx.avg_rank, "duration_s": ctx.duration_s, "winning_team": ctx.winning_team,
        "boon_version": BOON_VERSION,
    }])
    out = {"matches": matches, "item_events": items, "combat_events": combat, "state_1hz": state,
           "ability_events": abilities}
    frames = {t: out[t].select([pl.col(c).cast(dt) for c, dt in SCHEMAS[t].items()]) for t in SCHEMAS}
    if macro:
        frames |= extract_macro(demo, ctx, secs, grid, hero_to_acc, hero_to_team)
    frames["_diag"] = diag  # not persisted; logged per match
    return frames


def _conform(df: pl.DataFrame, table: str) -> pl.DataFrame:
    sch = MACRO_SCHEMAS[table]
    return df.select([(pl.col(c) if c in df.columns else pl.lit(None)).cast(dt).alias(c) for c, dt in sch.items()])


def _first_col(df: pl.DataFrame, *names: str) -> str | None:
    return next((n for n in names if n in df.columns), None)


def extract_macro(demo, ctx: MatchContext, secs: np.ndarray, grid: pl.DataFrame, hero_to_acc: dict,
                  hero_to_team: dict) -> dict[str, pl.DataFrame]:
    """Opt-in macro tables. Every dataset is optional: a missing dataset/column yields empty rows + a `_macro_diag`
    note instead of failing the replay. Stamina is not extracted: boon 0.19 exposes no per-tick stamina value
    (only `calculate_hero_stats` stamina *capacity*); StaminaConsumed user messages are not surfaced as a dataset."""
    out, diag = {}, {}
    tsec = lambda col: pl.col(col).map_batches(lambda t: pl.Series(_sec(secs, t)), return_dtype=pl.Float64)  # noqa: E731
    acc = lambda col: pl.col(col).cast(pl.Int64).replace_strict(hero_to_acc, default=None, return_dtype=pl.Int64)  # noqa: E731
    mid = pl.lit(ctx.match_id)
    # soul economy by source
    try:
        gs = demo.summary()["gold_sources"]
        tcol = _first_col(gs, "snapshot_time_s", "time_s", "game_time_s", "sample_time_s")
        sid = _first_col(gs, "steam_id")
        gs = gs.with_columns(match_id=mid,
                             t_sec=pl.col(tcol) if tcol else pl.lit(None, pl.Float64),
                             account_id=(pl.col(sid).cast(pl.Int64) - STEAM64_BASE) if sid else acc("hero_id"))
        out["soul_events"] = _conform(gs, "soul_events")
    except Exception as e:  # noqa: BLE001
        diag["soul_events"] = f"{type(e).__name__}: {e}"[:200]
        out["soul_events"] = _conform(pl.DataFrame(), "soul_events")
    # objective-style events
    rows = []
    try:
        demo.load(*MACRO_DATASETS)
    except Exception as e:  # noqa: BLE001
        diag["load"] = f"{type(e).__name__}: {e}"[:200]

    def add(df: pl.DataFrame, **cols) -> None:
        if df is not None and df.height:
            rows.append(_conform(df.with_columns(match_id=mid, **cols), "objective_events"))

    def ds(name: str) -> pl.DataFrame | None:
        try:
            return getattr(demo, name)
        except Exception as e:  # noqa: BLE001
            diag[name] = f"{type(e).__name__}: {e}"[:200]
            return None

    ob = ds("objectives")
    if ob is not None and ob.height:
        ob = ob.sort("tick")
        key = [c for c in ("entity_id", "entity_serial") if c in ob.columns]
        dead = ob.filter(pl.col("health") <= 0).group_by(key).agg(pl.all().first()) if key else ob.head(0)
        add(dead, t_sec=tsec("tick"), source=pl.lit("objectives"),
            event=pl.concat_str([pl.col("objective_type"), pl.lit("_destroyed")]), team=pl.col("team_num"),
            lane=pl.col("lane"), value=pl.col("max_health"))
        if "phase" in ob.columns:
            ph = ob.filter(pl.col("objective_type") == "patron").with_columns(
                chg=pl.col("phase") != pl.col("phase").shift(1).over(key or None)).filter(pl.col("chg").fill_null(True))
            add(ph, t_sec=tsec("tick"), source=pl.lit("objectives"), event=pl.lit("patron_phase"),
                team=pl.col("team_num"), value=pl.col("phase"), detail=pl.col("phase").cast(pl.String))
    mb = ds("mid_boss")
    add(mb, t_sec=tsec("tick"), source=pl.lit("mid_boss"), event=pl.col("event"), team=pl.col("team_num"))
    urn = ds("urn")
    if urn is not None and urn.height:
        add(urn, t_sec=tsec("tick"), source=pl.lit("urn"), event=pl.col("event"), team=pl.col("team_num"),
            hero_id=pl.col("hero_id"), account_id=acc("hero_id"))
    rf = ds("rift")
    if rf is not None and rf.height:
        for ev, col in (("announce", "announce_tick"), ("active", "active_tick"), ("captured", "capture_tick"),
                        ("expired", "expire_tick")):
            if col in rf.columns:
                add(rf.filter(pl.col(col).is_not_null()), t_sec=tsec(col), source=pl.lit("rift"), event=pl.lit(ev),
                    team=pl.col("winning_team"), lane=pl.col("lane"), value=pl.col("rift_num"))
    fs = ds("flex_slots")
    add(fs, t_sec=tsec("tick") if fs is not None and fs.height else pl.lit(None), source=pl.lit("flex_slots"),
        event=pl.lit("flex_slot_unlocked"), team=pl.col("team_num") if fs is not None and fs.height else pl.lit(None))
    ss = ds("sinners_sacrifice")
    if ss is not None and ss.height:
        life = ss.filter(pl.col("event").is_in(["spawned", "reset"]))
        add(life, t_sec=tsec("tick"), source=pl.lit("sinners_sacrifice"), event=pl.col("event"),
            team=pl.col("team_num"))
        # the jar's health floors at 1 (cv 6897): payout = first hit that brings an entity to ≤ 1 HP
        ek = [c for c in ("entity_id", "entity_serial") if c in ss.columns]
        paid = ss.filter((pl.col("event") == "hit") & (pl.col("health") <= 1)).sort("tick")
        paid = paid.unique(ek, keep="first", maintain_order=True) if ek else paid
        add(paid, t_sec=tsec("tick"), source=pl.lit("sinners_sacrifice"), event=pl.lit("payout"),
            team=pl.col("team_num"), hero_id=pl.col("attacker_hero_id"), account_id=acc("attacker_hero_id"),
            value=pl.col("damage"))
    out["objective_events"] = (pl.concat(rows, how="vertical_relaxed") if rows
                               else _conform(pl.DataFrame(), "objective_events"))
    # per-second extras
    try:
        snap = demo.snapshots("player_ticks", ticks=grid["tick"].to_list())
        have = [c for c in MACRO_TICK_COLS if c in snap.columns]
        pm = (snap.select("tick", pl.col("hero_id").cast(pl.Int64), *have).join(grid, on="tick")
              .with_columns(match_id=mid, account_id=acc("hero_id")))
        out["player_macro_1hz"] = _conform(pm, "player_macro_1hz")
        missing = sorted(set(MACRO_TICK_COLS) - set(have))
        if missing:
            diag["player_macro_1hz_missing"] = missing
        empty = [c for c in have if pm[c].null_count() == pm.height]
        if empty:  # e.g. boon_count is never populated in cv 6897 replays (Boon = f(net worth), see dlanalyze)
            diag["player_macro_1hz_all_null"] = empty
    except Exception as e:  # noqa: BLE001
        diag["player_macro_1hz"] = f"{type(e).__name__}: {e}"[:200]
        out["player_macro_1hz"] = _conform(pl.DataFrame(), "player_macro_1hz")
    out["_macro_diag"] = pl.DataFrame({"note": [f"{k}: {v}" for k, v in diag.items()]}, schema={"note": pl.String})
    return out


def _reconcile_inventory(inv: pl.DataFrame, items: pl.DataFrame, comps: pl.DataFrame,
                         upgrade_ids: set[int] | None, tol_ticks: int) -> tuple[pl.DataFrame, dict]:
    """Cross-check boon's shop events against 1 Hz inventory (`upgrade_ids`) diffs.

    An item that leaves a player's inventory between two samples with no boon sold/consumed
    event for it in that window (widened by `tol_ticks` before the earlier sample, because the
    inventory vector updates ~1 s after the shop event) becomes a derived event at the later sample:
    `consumed_derived` if boon saw an upgrade purchase listing it as a component, else `sell_derived`."""
    empty = pl.DataFrame(schema={"tick": pl.Int32, "hero_id": pl.Int64, "ability_id": pl.UInt32, "action": pl.String})
    inv = inv.select("tick", "hero_id", "upgrade_ids").drop_nulls().sort("hero_id", "tick")
    if inv.is_empty():
        return empty, {"inventory_samples": 0}
    inv = inv.with_columns(
        prev_tick=pl.col("tick").shift(1).over("hero_id"),
        prev_ids=pl.col("upgrade_ids").shift(1).over("hero_id"),
    ).drop_nulls("prev_tick")
    diffs = []
    for kind, a, b in (("removed", "prev_ids", "upgrade_ids"), ("added", "upgrade_ids", "prev_ids")):
        d = (inv.select("hero_id", "prev_tick", "tick", pl.col(a).list.set_difference(pl.col(b)).alias("ability_id"))
             .explode("ability_id").drop_nulls("ability_id").with_columns(pl.col("ability_id").cast(pl.UInt32)))
        if upgrade_ids:
            d = d.filter(pl.col("ability_id").is_in(list(upgrade_ids)))
        diffs.append(d.with_columns(kind=pl.lit(kind)))
    removed, added = diffs

    def explained(d: pl.DataFrame, ev: pl.DataFrame) -> pl.DataFrame:
        hit = (d.with_row_index("rid").join(ev.select("hero_id", "ability_id", pl.col("tick").alias("ev_tick")),
                                            on=["hero_id", "ability_id"])
               .filter((pl.col("ev_tick") > pl.col("prev_tick") - tol_ticks) & (pl.col("ev_tick") <= pl.col("tick"))))
        return d.with_row_index("rid").join(hit.select("rid").unique(), on="rid", how="anti").drop("rid")

    out_ev = items.filter(pl.col("action").is_in(["sell", "consumed"]))
    in_ev = items.filter(pl.col("action").is_in(["buy", "upgrade"]))
    missing_out = explained(removed, out_ev)
    missing_in = explained(added, in_ev)
    not_component = explained(missing_out, comps.select("hero_id", "tick", "ability_id"))
    derived = pl.concat([
        missing_out.join(not_component.select("hero_id", "tick", "ability_id"), on=["hero_id", "tick", "ability_id"],
                         how="anti").with_columns(action=pl.lit("consumed_derived")),
        not_component.with_columns(action=pl.lit("sell_derived")),
    ]).select(pl.col("tick").cast(pl.Int32), "hero_id", "ability_id", "action")
    diag = {
        "inventory_removals": removed.height, "removals_without_boon_event": missing_out.height,
        "inventory_additions": added.height, "additions_without_boon_event": missing_in.height,
        "boon_sell": int((items["action"] == "sell").sum()), "boon_consumed": int((items["action"] == "consumed").sum()),
    }
    return (derived if derived.height else empty), diag


def _mod_flags(am: pl.DataFrame, flag_map: dict[int, int], secs: np.ndarray, rate: int, go: int) -> pl.DataFrame:
    """Per (hero_id, t_sec) OR of category bits for modifiers active at any time in [t_sec, t_sec+1)."""
    empty = pl.DataFrame(schema={"hero_id": pl.Int64, "t_sec": pl.Int32, "active_mod_flags": pl.UInt64})
    am = am.filter(pl.col("modifier_id").is_in(list(flag_map)))
    if am.is_empty():
        return empty
    am = am.with_columns(bit=pl.col("modifier_id").replace_strict(flag_map, return_dtype=pl.UInt64))
    keys = ["hero_id", "serial", "modifier_id"]
    starts = am.filter(pl.col("event") == "applied").select(*keys, "bit", "duration", pl.col("tick").alias("start")).sort("start")
    ends = am.filter(pl.col("event") == "removed").select(*keys, pl.col("tick").alias("end")).sort("end")
    iv = starts.join_asof(ends, left_on="start", right_on="end", by=keys, strategy="forward")
    iv = iv.with_columns(
        end=pl.coalesce(
            pl.col("end"),
            pl.when(pl.col("duration") > 0).then(pl.col("start") + (pl.col("duration") * rate).cast(pl.Int32)),
            pl.lit(go),
        ).clip(upper_bound=go)
    ).filter(pl.col("end") >= pl.col("start"))
    if iv.is_empty():
        return empty
    iv = iv.with_columns(
        k0=pl.Series(np.floor(_sec(secs, iv["start"]))).clip(lower_bound=0).cast(pl.Int32),
        k1=pl.Series(np.floor(_sec(secs, iv["end"]))).cast(pl.Int32),
    ).filter(pl.col("k1") >= pl.col("k0"))
    return (
        iv.select("hero_id", "bit", pl.int_ranges("k0", pl.col("k1") + 1, dtype=pl.Int32).alias("t_sec"))
        .explode("t_sec")
        .group_by("hero_id", "t_sec")
        .agg(pl.col("bit").bitwise_or().alias("active_mod_flags"))
    )


# --------------------------------------------------------------------------- orchestration
@dataclass
class Stage2Stats:
    attempted: int = 0
    parsed: int = 0
    failed: dict[str, int] = field(default_factory=dict)
    skipped_already_done: int = 0
    tmp_dirs: set[Path] = field(default_factory=set)
    team_mismatch: int = 0
    diag: dict = field(default_factory=dict)


def make_tmp_dirs() -> tuple[Path | None, Path]:
    shm = None
    if os.path.isdir("/dev/shm") and os.access("/dev/shm", os.W_OK):
        shm = Path(tempfile.mkdtemp(prefix="dlcollect-", dir="/dev/shm"))
    disk = Path(tempfile.mkdtemp(prefix="dlcollect-"))
    return shm, disk


def process_one(row: dict, ctx: MatchContext, client: PoliteClient, shm: Path | None, disk: Path,
                touched: set[Path], macro: bool = False) -> dict[str, pl.DataFrame]:
    paths = [d / f"{ctx.match_id}{ext}" for d in filter(None, (shm, disk)) for ext in (".dem.bz2", ".dem")]
    try:
        dem = download_demo(client, row["demo_url"], ctx.match_id, shm, disk, touched)
        try:
            demo = boon.Demo(str(dem), preload=False)
            return extract(demo, ctx, macro=macro)
        except StageError:
            raise
        except (boon.InvalidDemoError, boon.DemoHeaderError, boon.DemoInfoError, boon.DemoMessageError) as e:
            raise StageError("parse", f"{type(e).__name__}: {e}") from e
        except Exception as e:  # noqa: BLE001 - never crash the run on one replay
            raise StageError("extract", f"{type(e).__name__}: {e}") from e
    finally:
        for p in paths:
            try:
                p.unlink()
            except FileNotFoundError:
                pass


def run_stage2(*, shortlist: pl.DataFrame, players: pl.DataFrame, sink: Sink, workers: int, max_demos: int,
               ctx_factory: Callable[[dict], MatchContext], retry_failed: bool, log,
               replay_interval: float = 1.0, skip_ids: set[int] | None = None,
               extract_macro: bool = False) -> Stage2Stats:
    st = Stage2Stats()
    done = sink.processed_ids() | (skip_ids or set())
    failed = sink.failed()
    if not retry_failed and failed.height:
        done |= set(failed.filter(~pl.col("retryable"))["match_id"].to_list())
    todo = [r for r in shortlist.filter(pl.col("demo_url").is_not_null()).iter_rows(named=True)]
    st.skipped_already_done = sum(1 for r in todo if r["match_id"] in done)
    todo = [r for r in todo if r["match_id"] not in done][:max_demos]
    log(f"[stage2] {len(todo)} replays queued (skipping {st.skipped_already_done} already processed), workers={workers}")
    if not todo:
        return st

    client = PoliteClient(min_interval=replay_interval, max_retries=5, read_timeout=180.0)
    shm, disk = make_tmp_dirs()
    st.tmp_dirs |= {p for p in (shm, disk) if p}
    touched: set[Path] = set()
    lock = threading.Lock()
    t0 = time.time()
    try:
        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="sieve") as pool:
            queue = list(todo)
            running: dict[Future, tuple[dict, MatchContext, float]] = {}

            def submit():
                while queue and len(running) < workers:
                    r = queue.pop(0)
                    ctx = ctx_factory(r)
                    running[pool.submit(process_one, r, ctx, client, shm, disk, touched, extract_macro)] = (
                        r, ctx, time.time())

            submit()
            while running:
                finished, _ = wait(running, return_when=FIRST_COMPLETED)
                for fut in finished:
                    r, ctx, started = running.pop(fut)
                    st.attempted += 1
                    try:
                        frames = fut.result()
                        diag = frames.pop("_diag", {})
                        mdiag = frames.pop("_macro_diag", None)
                        if mdiag is not None and mdiag.height:
                            log(f"[stage2] macro {ctx.match_id}: " + "; ".join(mdiag["note"].to_list())[:300])
                        st.diag[ctx.match_id] = diag
                        sink.add(ctx.client_version, frames)
                        st.parsed += 1
                        log(f"[stage2] ok   {ctx.match_id} cv={ctx.client_version} "
                            f"state={frames['state_1hz'].height} combat={frames['combat_events'].height} "
                            f"items={frames['item_events'].height} abilities={frames['ability_events'].height} "
                            f"inv-recon={diag} ({time.time() - started:.0f}s) "
                            f"[{st.attempted}/{len(todo)}, {time.time() - t0:.0f}s elapsed]")
                    except StageError as e:
                        with lock:
                            st.failed[e.error_type] = st.failed.get(e.error_type, 0) + 1
                        sink.log_failure(ctx.match_id, e.error_type, e.http_status, BOON_VERSION, e.message, e.retryable)
                        log(f"[stage2] FAIL {ctx.match_id} {e.error_type} http={e.http_status} {e.message[:120]}")
                submit()
    finally:
        sink.flush()
        client.close()
        for d in st.tmp_dirs:
            for p in list(d.glob("*.dem*")):
                p.unlink(missing_ok=True)
    return st


def leftover_replays(dirs: set[Path], extra_roots: list[Path]) -> list[Path]:
    found = []
    for d in list(dirs) + extra_roots:
        if d.exists():
            found += [p for p in d.rglob("*") if p.name.endswith((".dem", ".dem.bz2"))]
    return found


def cleanup_tmp_dirs(dirs: set[Path]) -> None:
    for d in dirs:
        shutil.rmtree(d, ignore_errors=True)


__all__ = ["run_stage2", "extract", "MatchContext", "SCHEMAS", "BOON_VERSION", "leftover_replays", "cleanup_tmp_dirs",
           "StageError"]
