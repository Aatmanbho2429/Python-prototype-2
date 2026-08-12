"""
timing.py — a tiny instrumentation helper.

Usage:
    sw = Stopwatch()
    with sw.measure("gabor_rose"):
        ...

    sw.summary()  -> [{"phase": "gabor_rose", "total_ms": 412.3, "count": 158,
                       "avg_ms": 2.6, "pct": 8.1}, ...]

Every call site takes an optional `sw=None` and no-ops via NOOP when the
caller doesn't care about timing, so instrumentation never gets in the way
of using pipeline.py as a plain library.
"""
from __future__ import annotations

import time
import threading
import contextlib


class Stopwatch:
    def __init__(self, label: str = ""):
        self.label = label
        self.t_created = time.perf_counter()
        self._totals: dict[str, float] = {}
        self._counts: dict[str, int] = {}
        self._max: dict[str, float] = {}
        self._slowest: dict[str, list] = {}  # phase -> [(duration_ms, detail), ...] top 5
        self._lock = threading.Lock()

    def measure(self, phase: str, detail: str = ""):
        return _Ctx(self, phase, detail)

    def add(self, phase: str, duration: float, detail: str = ""):
        ms = duration * 1000.0
        with self._lock:
            self._totals[phase] = self._totals.get(phase, 0.0) + duration
            self._counts[phase] = self._counts.get(phase, 0) + 1
            self._max[phase] = max(self._max.get(phase, 0.0), ms)
            bucket = self._slowest.setdefault(phase, [])
            bucket.append((ms, detail))
            bucket.sort(key=lambda x: -x[0])
            del bucket[5:]

    def elapsed(self):
        return time.perf_counter() - self.t_created

    def summary(self):
        with self._lock:
            grand_total = sum(self._totals.values()) or 1e-9
            rows = []
            for phase, total in sorted(self._totals.items(), key=lambda kv: -kv[1]):
                count = self._counts[phase]
                rows.append(
                    {
                        "phase": phase,
                        "total_ms": round(total * 1000, 1),
                        "count": count,
                        "avg_ms": round((total / count) * 1000, 2) if count else 0.0,
                        "max_ms": round(self._max.get(phase, 0.0), 2),
                        "pct": round(100 * total / grand_total, 1),
                        "slowest": [
                            {"ms": round(ms, 1), "detail": d} for ms, d in self._slowest.get(phase, [])
                        ],
                    }
                )
            return rows

    def as_text(self, wall_total=None):
        rows = self.summary()
        lines = [f"--- timing summary{f' ({self.label})' if self.label else ''} ---"]
        if wall_total is not None:
            lines.append(f"wall clock total: {wall_total*1000:.1f} ms")
        width = max((len(r["phase"]) for r in rows), default=10)
        for r in rows:
            lines.append(
                f"  {r['phase']:<{width}}  total {r['total_ms']:>9.1f} ms  "
                f"({r['pct']:>5.1f}%)  n={r['count']:<5}  avg {r['avg_ms']:>7.2f} ms  "
                f"max {r['max_ms']:>8.1f} ms"
            )
            for s in r["slowest"][:3]:
                lines.append(f"      slowest: {s['ms']:>8.1f} ms  {s['detail']}")
        return "\n".join(lines)


class _Ctx:
    __slots__ = ("sw", "phase", "detail", "t0")

    def __init__(self, sw: Stopwatch, phase: str, detail: str):
        self.sw = sw
        self.phase = phase
        self.detail = detail

    def __enter__(self):
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *exc):
        self.sw.add(self.phase, time.perf_counter() - self.t0, self.detail)
        return False


class _NoopCtx:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class _NoopStopwatch:
    """Used when sw=None is passed around — every call is a cheap no-op."""

    _ctx = _NoopCtx()

    def measure(self, phase: str, detail: str = ""):
        return self._ctx

    def add(self, *a, **k):
        pass


NOOP = _NoopStopwatch()


def sw_or_noop(sw):
    return sw if sw is not None else NOOP
