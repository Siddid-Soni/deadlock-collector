"""Buffered, compacted, client_version-partitioned Parquet sink + failure log."""

from __future__ import annotations

import datetime as dt
import uuid
from pathlib import Path

import polars as pl

TABLES = ["matches", "item_events", "combat_events", "state_1hz", "ability_events"]
# written only when a replay was extracted with --extract-macro (frames carry them); default runs never create them
MACRO_TABLES = ["soul_events", "objective_events", "player_macro_1hz"]
SORT_KEYS = {
    "matches": ["match_id"],
    "item_events": ["match_id", "account_id", "t_sec"],
    "combat_events": ["match_id", "t_sec"],
    "state_1hz": ["match_id", "account_id", "t_sec"],
    "ability_events": ["match_id", "account_id", "t_sec"],
    "soul_events": ["match_id", "account_id", "t_sec"],
    "objective_events": ["match_id", "t_sec"],
    "player_macro_1hz": ["match_id", "account_id", "t_sec"],
}
FAILED_SCHEMA = {
    "match_id": pl.UInt64, "error_type": pl.String, "http_status": pl.Int32, "boon_version": pl.String,
    "message": pl.String, "retryable": pl.Boolean, "failed_at": pl.Datetime("us", "UTC"),
}
ZSTD_LEVEL = 12


def _write(df: pl.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    df.write_parquet(tmp, compression="zstd", compression_level=ZSTD_LEVEL, statistics=True)
    tmp.replace(path)


class Sink:
    def __init__(self, root: Path, flush_every: int = 25):
        self.root, self.flush_every = root, flush_every
        self._buf: dict[int, dict[str, list[pl.DataFrame]]] = {}
        self._pending = 0
        root.mkdir(parents=True, exist_ok=True)
        for stale in root.rglob("*.tmp"):  # leftovers from a killed run
            stale.unlink()

    # ---- idempotency -------------------------------------------------------
    def processed_ids(self) -> set[int]:
        files = list((self.root / "matches").rglob("*.parquet"))
        if not files:
            return set()
        return set(pl.concat([pl.read_parquet(f, columns=["match_id"]) for f in files])["match_id"].to_list())

    def failed(self) -> pl.DataFrame:
        p = self.root / "failed_matches.parquet"
        return pl.read_parquet(p) if p.exists() else pl.DataFrame(schema=FAILED_SCHEMA)

    def log_failure(self, match_id: int, error_type: str, http_status: int | None, boon_version: str,
                    message: str, retryable: bool) -> None:
        row = pl.DataFrame([{
            "match_id": match_id, "error_type": error_type, "http_status": http_status, "boon_version": boon_version,
            "message": message[:500], "retryable": retryable, "failed_at": dt.datetime.now(dt.timezone.utc),
        }], schema=FAILED_SCHEMA)
        _write(pl.concat([self.failed(), row]), self.root / "failed_matches.parquet")

    # ---- buffering ---------------------------------------------------------
    def add(self, client_version: int, frames: dict[str, pl.DataFrame]) -> None:
        part = self._buf.setdefault(client_version, {t: [] for t in TABLES + MACRO_TABLES})
        for t in TABLES:
            part[t].append(frames[t])
        for t in MACRO_TABLES:
            if t in frames:
                part[t].append(frames[t])
        self._pending += 1
        if self._pending >= self.flush_every:
            self.flush()

    def flush(self) -> None:
        """Write one file per (table, client_version) for everything buffered.

        Event tables are renamed into place before `matches`, so a match is only marked
        processed once all of its rows are durable."""
        if not self._pending:
            return
        stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%S")
        for cv, part in self._buf.items():
            name = f"part-{stamp}-{uuid.uuid4().hex[:8]}.parquet"
            for t in TABLES[1:] + MACRO_TABLES + TABLES[:1]:
                if part[t]:
                    df = pl.concat(part[t], how="vertical_relaxed").sort(SORT_KEYS[t])
                    _write(df, self.root / t / f"client_version={cv}" / name)
        self._buf.clear()
        self._pending = 0

    def compact(self) -> int:
        """Merge each partition's part files into a single file. Returns partitions rewritten."""
        n = 0
        for t in TABLES + MACRO_TABLES:
            for pdir in sorted((self.root / t).glob("client_version=*")):
                parts = sorted(pdir.glob("part-*.parquet"))
                if len(parts) <= 1:
                    continue
                df = pl.concat([pl.read_parquet(p) for p in parts], how="vertical_relaxed")
                if t == "matches":
                    df = df.unique("match_id", keep="last")
                stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%S")
                _write(df.sort(SORT_KEYS[t]), pdir / f"part-{stamp}-compacted.parquet")
                for p in parts:
                    p.unlink()
                n += 1
        return n

    # ---- reporting ---------------------------------------------------------
    def disk_bytes(self) -> int:
        return sum(p.stat().st_size for p in self.root.rglob("*.parquet"))

    def table_bytes(self) -> dict[str, int]:
        return {t: sum(p.stat().st_size for p in (self.root / t).rglob("*.parquet")) for t in TABLES}
