"""Versioned asset snapshots and start_time -> client_version mapping."""

from __future__ import annotations

import bisect
import datetime as dt
import json
from pathlib import Path

from .config import API
from .http import PoliteClient


class VersionMap:
    """Maps a match start_time to the client_version live at that moment.

    Built from /v1/assets/steam-info/all (client_version + version_datetime, treated as UTC).
    The demo header's `build` is a different counter and is not used for this.
    """

    def __init__(self, steam_infos: list[dict]):
        rows = sorted(
            (dt.datetime.fromisoformat(r["version_datetime"]).replace(tzinfo=dt.timezone.utc), int(r["client_version"]))
            for r in steam_infos
            if r.get("version_datetime")
        )
        self._times = [t for t, _ in rows]
        self._versions = [v for _, v in rows]

    def at(self, ts: dt.datetime) -> int | None:
        i = bisect.bisect_right(self._times, ts) - 1
        return self._versions[i] if i >= 0 else None

    @property
    def latest(self) -> int:
        return self._versions[-1]

    def window(self, since: dt.datetime) -> list[tuple[int, str]]:
        start = max(0, bisect.bisect_right(self._times, since) - 1)
        return [(v, t.isoformat()) for t, v in zip(self._times[start:], self._versions[start:])]


def fetch_version_map(api: PoliteClient) -> tuple[VersionMap, list[dict], list[int]]:
    infos = api.get_json(f"{API}/v1/assets/steam-info/all")
    versions = api.get_json(f"{API}/v1/assets/client-versions")
    return VersionMap(infos), infos, versions


def snapshot_assets(api: PoliteClient, out_dir: Path, client_version: int, infos: list[dict], versions: list[int]) -> Path:
    """Save items/heroes/modifiers (versioned) + client-versions/steam-info under patch_assets/<cv>/."""
    d = out_dir / "patch_assets" / str(client_version)
    done = d / "_COMPLETE"
    if done.exists():
        return d
    d.mkdir(parents=True, exist_ok=True)
    for name in ("items", "heroes", "modifiers"):
        payload = api.get_json(f"{API}/v1/assets/{name}", params={"client_version": client_version})
        _write_json(d / f"{name}.json", payload)
    _write_json(d / "client_versions.json", versions)
    _write_json(d / "steam_info_all.json", infos)
    done.write_text(dt.datetime.now(dt.timezone.utc).isoformat())
    return d


def load_asset(out_dir: Path, client_version: int, name: str):
    return json.loads((out_dir / "patch_assets" / str(client_version) / f"{name}.json").read_text())


def _write_json(path: Path, payload) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, separators=(",", ":")))
    tmp.replace(path)
