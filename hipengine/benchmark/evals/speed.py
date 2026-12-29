"""What a run cost: time, tokens and energy, also per passed answer."""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping
from contextlib import contextmanager
import json
from pathlib import Path
from statistics import fmean, quantiles
import threading
import time
from typing import Any

HWMON = Path("/sys/class/hwmon")
SAMPLE_S = 1.0


def _power_files(root: Path) -> list[Path]:
    """One power reading per AMD GPU of this computer."""

    found = []
    for device in sorted(root.glob("hwmon*")):
        if (device / "name").read_text().strip() == "amdgpu":
            found += [path for name in ("power1_average", "power1_input") if (path := device / name).exists()][:1]
    return found


@contextmanager
def sampled_power(output: Path) -> Iterator[None]:
    """Append the GPU power to ``output`` while the block runs. Does nothing without a reading."""

    files, stop = _power_files(HWMON), threading.Event()

    def sample() -> None:
        with output.open("a", encoding="utf-8") as stream:
            while True:
                try:
                    watts = sum(int(path.read_text()) for path in files) / 1e6
                except (OSError, ValueError):
                    watts = None
                if watts is not None:
                    stream.write(json.dumps({"time": time.time(), "watts": watts}) + "\n")
                if stop.wait(SAMPLE_S):
                    return

    thread = threading.Thread(target=sample, daemon=True)
    if files:
        thread.start()
    try:
        yield
    finally:
        stop.set()
        if files:
            thread.join()


def _busy(rows: Iterable[Mapping[str, Any]]) -> list[tuple[float, float]]:
    """The periods with at least one open request. Leaves out the pause before a run is continued."""

    periods: list[tuple[float, float]] = []
    for start, end in sorted((row["started_at"], row["started_at"] + row["reply"]["seconds"]) for row in rows):
        if periods and start <= periods[-1][1]:
            periods[-1] = (periods[-1][0], max(end, periods[-1][1]))
        else:
            periods.append((start, end))
    return periods


def measure(records: Iterable[Mapping[str, Any]], power: Iterable[Mapping[str, float]] = ()) -> dict[str, Any]:
    """Totals over the answered items. Rates count all requests that ran at once."""

    rows = [row for row in records if row["reply"] is not None and row["reply"]["seconds"] > 0]
    total = {name: sum(row["reply"][name] for row in rows)
             for name in ("prompt_tokens", "cached_tokens", "completion_tokens", "accepted_draft_tokens")}
    periods, passed = _busy(rows), sum(row["verdict"]["passed"] for row in rows)
    seconds = sum(end - start for start, end in periods)
    watts = [sample["watts"] for sample in power if any(start <= sample["time"] <= end for start, end in periods)]
    energy_wh = fmean(watts) * seconds / 3600 if watts else None
    latencies = [row["reply"]["seconds"] for row in rows]
    deciles = quantiles(latencies, n=10, method="inclusive") if len(rows) > 1 else latencies * 9

    def per_pass(value: float | None) -> float | None:
        return value / passed if passed and value is not None else None

    return {"answers": len(rows), "passed": passed, "seconds": seconds, **total,
            "output_tokens_per_s": total["completion_tokens"] / seconds if seconds else None,
            "latency_p50_s": deciles[4] if rows else None, "latency_p90_s": deciles[8] if rows else None,
            "mean_watts": fmean(watts) if watts else None, "energy_wh": energy_wh,
            "per_pass": {"seconds": per_pass(seconds), "output_tokens": per_pass(total["completion_tokens"]),
                         "energy_wh": per_pass(energy_wh)}}


def table(columns: Mapping[str, Mapping[str, Any]], first: Mapping[str, Iterable[str]] | None = None) -> str:
    """The measurements side by side, one column per run or task, below the rows of ``first``."""

    def share(part: str, whole: str):
        return lambda m: f"{m[part] / m[whole]:.0%}" if m[whole] else "-"

    def number(*path: str, form: str = ",.0f"):
        def show(m: Any) -> str:
            for key in path:
                m = m[key]
            return "-" if m is None else format(m, form)
        return show

    lines = {"time, s": number("seconds"), "input tokens": number("prompt_tokens"),
             "  from cache": share("cached_tokens", "prompt_tokens"), "output tokens": number("completion_tokens"),
             "  from drafts": share("accepted_draft_tokens", "completion_tokens"),
             "output tokens/s, all requests": number("output_tokens_per_s", form=".1f"),
             "latency, s, median": number("latency_p50_s", form=".1f"),
             "latency, s, p90": number("latency_p90_s", form=".1f"), "GPU power, W": number("mean_watts"),
             "energy, Wh": number("energy_wh", form=".2f"), "per passed answer: s": number("per_pass", "seconds", form=".1f"),
             "  output tokens": number("per_pass", "output_tokens"), "  mWh": lambda m: (
                 "-" if m["per_pass"]["energy_wh"] is None else f"{m['per_pass']['energy_wh'] * 1000:.0f}")}
    rows = [["", *columns], *([label, *cells] for label, cells in (first or {}).items()),
            *([label, *(show(m) for m in columns.values())] for label, show in lines.items())]
    width = max(12, *map(len, columns)) + 2
    return "\n".join(f"{row[0]:30}" + "".join(f"{cell:>{width}}" for cell in row[1:]) for row in rows)
