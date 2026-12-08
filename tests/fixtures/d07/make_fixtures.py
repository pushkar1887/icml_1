"""Regenerates the tiny AZT1D-format CSVs in this folder (deterministic): python tests/fixtures/d07/make_fixtures.py

Format of the real files (checked 2026-12-08): header EventDateTime,DeviceMode,BolusType,Basal,CorrectionDelivered,
TotalBolusInsulinDelivered,FoodDelivered,CarbSize,CGM; local time to the second; CGM integer mg/dL; LO/HI as 40/400.
  Subject_1  clean :04:00 phase, 5 d, LO run (3 slots, ends in a gap), HI run (2 slots), one 15-min gap
  Subject_2  seconds jitter (+-6 s per step) and a phase change after a gap, 5 d
  Subject_3  event rows: same-timestamp copies (forward-filled), and an interleaved second series 1 min apart
  Subject_4  2 d only (too short)
  Subject_5  5 d but 60% of readings missing (too sparse)
  Subject_6..12  plain, 4.5-5.5 d, a few random gaps
"""
from pathlib import Path

import numpy as np
import pandas as pd

HEAD = "EventDateTime,DeviceMode,BolusType,Basal,CorrectionDelivered,TotalBolusInsulinDelivered,FoodDelivered,CarbSize,CGM"
OUT = Path(__file__).parent


def glucose(n, seed):
    rng = np.random.default_rng(seed)
    x = 140 + 40 * np.sin(np.arange(n) / 288 * 2 * np.pi * 3) + np.cumsum(rng.normal(0, 3, n))
    return np.clip(np.round(x), 60, 330).astype(int)


def write(name, times, vals, extra_rows=()):
    rows = [(t, v) for t, v in zip(times, vals)] + list(extra_rows)
    rows.sort(key=lambda r: r[0])           # stable: extra rows come after the sensor row at equal times
    lines = [HEAD] + [f"{pd.Timestamp(t):%Y-%m-%d %H:%M:%S},,,,,,,,{v}" for t, v in rows]
    (OUT / name).write_text("\n".join(lines) + "\n")


def grid(start, n, step_s=300, jitter=None):
    t = pd.Timestamp(start) + pd.to_timedelta(np.arange(n) * step_s, unit="s")
    return t if jitter is None else t + pd.to_timedelta(jitter, unit="s")


# 1: clean, LO then gap, HI
n = 5 * 288
v = glucose(n, 1)
v[400:403] = 40
v[700:702] = 400
t = grid("2023-12-08 00:04:00", n)
keep = np.ones(n, bool)
keep[403:408] = False       # signal lost right after the LO run
keep[900:903] = False       # 15-min gap
write("Subject_1.csv", t[keep], v[keep])

# 2: jitter and phase change
n = 5 * 288
rng = np.random.default_rng(2)
v = glucose(n, 2)
jit = np.cumsum(rng.integers(-6, 7, n))
t = grid("2023-12-10 00:00:02", n, jitter=np.clip(jit, -100, 100))
shift = np.zeros(n)
shift[800:] = 180                                  # sensor change: phase moves by 3 min
t = t + pd.to_timedelta(shift, unit="s")
keep = np.ones(n, bool)
keep[800:806] = False
write("Subject_2.csv", t[keep], v[keep])

# 3: duplicates and an interleaved series
n = 5 * 288
v = glucose(n, 3)
t = grid("2023-12-09 00:00:00", n)
extra = []
for i in range(50, n, 41):                         # bolus rows at the same timestamp, value copied
    extra.append((t[i], int(v[i])))
    extra.append((t[i], int(v[i])))
for i in range(600, 606):                          # second series a minute later, different values
    extra.append((t[i] + pd.Timedelta(minutes=1), int(v[i]) + 40))
write("Subject_3.csv", t, v, extra)

# 4 short, 5 sparse, 6..12 plain
write("Subject_4.csv", grid("2023-12-12 00:00:00", 2 * 288), glucose(2 * 288, 4))
n = 5 * 288
keep = np.random.default_rng(5).random(n) < 0.40
write("Subject_5.csv", grid("2023-12-13 00:00:00", n)[keep], glucose(n, 5)[keep])
for k in range(6, 13):
    n = int((4.5 + 0.15 * (k - 6)) * 288)
    keep = np.random.default_rng(k).random(n) > 0.02
    write(f"Subject_{k}.csv", grid(f"2024-01-{k:02d} 00:01:00", n)[keep], glucose(n, k)[keep])

# Header variant of the real Subject 14: glucose column "Readings (CGM / BGM)", columns in another order, 4.5 d.
# Not named Subject_*.csv, so the main fixture set (12 patients) is unchanged.
n = int(4.5 * 288)
v = glucose(n, 14)
t = grid("2024-01-13 00:03:00", n)
cols = "EventDateTime,Basal,BolusType,CarbSize,CorrectionDelivered,FoodDelivered,Readings (CGM / BGM),TotalBolusInsulinDelivered,DeviceMode"
(OUT / "variant_header_14.csv").write_text("\n".join([cols] + [f"{x:%Y-%m-%d %H:%M:%S},,,,,,{y},," for x, y in zip(t, v)]) + "\n")
