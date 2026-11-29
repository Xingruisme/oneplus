#!/usr/bin/env python3
"""
The OnePlus Pad's map, carrier by carrier, for a frequency-sweep recording (2026-11-29): one small panel per carrier,
each panel the whole 38 x 54 map. Reads frames.npz + meta.json of pad_body_sweep.py / phone_body_sweep.py run
folders; nothing is re-recorded and no file of the recording is changed.

   python pad_map_by_carrier.py                          every recording in data_oneplus/body_sweep
   python pad_map_by_carrier.py data_oneplus/body_sweep/<run> [...]

Two figures per recording, written into its folder:
  map_change_by_carrier.png   per node: rms change from one frame to the next while the carrier is ON [counts], log
                              colour scale 1..700; grey = the node did not change at all in those frames
  map_shift_by_carrier.png    per node: mean of the ON frames minus mean of the OFF frames of that carrier [counts].
                              Where the map stood still in the OFF blocks, OFF is one frozen frame.
Blocks and guards as phone_body_sweep.activity_curve (frame pairs with both frames inside a block, 0.35 s after its
start and 0.1 s before its end). The same colour scales in every recording, so the figures can be laid side by side.
Panel titles: '(map still)' = more than 60 % of the frame pairs of the ON blocks did not change at all,
'(partly still)' = more than 5 %. A control recording (--no-tx) has ON blocks in which nothing was transmitted.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm, SymLogNorm

HERE = Path(__file__).resolve().parent
RUNS = HERE / "data_oneplus" / "body_sweep"
GUARD = (0.35, 0.1)
INK = "#1a1a1a"


def maps(d: Path):
    z = np.load(d / "frames.npz")
    F, t = z["F"].astype(float), z["t"]
    m = json.loads((d / "meta.json").read_text())
    t0, b = m["t_first"], m["args"]["block"]
    g0, g1 = (m.get("guard_s") or {}).get("start", GUARD[0]), (m.get("guard_s") or {}).get("end", GUARD[1])
    dF = np.diff(F, axis=0)
    out = []
    for ci, hz in enumerate(m["carriers_hz_actual"]):
        on, off = np.zeros(len(t), bool), np.zeros(len(t), bool)
        for bl in m["blocks"]:
            if bl["carrier"] == ci:
                on |= (t >= t0 + bl["on"] + g0) & (t <= t0 + bl["on"] + b - g1)
                off |= (t >= t0 + bl["off"] + g0) & (t <= t0 + bl["off"] + b - g1)
        pon = on[1:] & on[:-1]
        if not pon.any() or not off.any():
            continue
        still = float((~(dF[pon] != 0).any(axis=(1, 2))).mean())
        out.append((hz / 1e3, np.sqrt((dF[pon] ** 2).mean(0)), F[on].mean(0) - F[off].mean(0), still))
    return m, out


def grid(rows, k, norm, cmap, label, title, note, path, mask_zero):
    n = len(rows)
    ncol = 7 if n <= 35 else 10
    nrow = int(np.ceil((n + 1) / ncol))
    fig, axs = plt.subplots(nrow, ncol, figsize=(2.0 * ncol, 1.72 * nrow + 0.5), constrained_layout=True, squeeze=False)
    cm = plt.get_cmap(cmap).copy()
    cm.set_bad("#eeeeee")
    im = None
    for i, a in enumerate(axs.flat):
        a.set_xticks([]); a.set_yticks([])
        if i >= n:
            a.axis("off")
            if i == n:
                a.text(0, 0.95, note, transform=a.transAxes, va="top", fontsize=7.5, color=INK).set_in_layout(False)
            continue
        f, A, still = rows[i][0], rows[i][k], rows[i][3]
        im = a.imshow(np.ma.masked_where(A == 0, A) if mask_zero else A, norm=norm, cmap=cm, aspect="auto",
                      interpolation="nearest")
        a.set_title((f"{f:.1f} kHz" if f >= 10 else f"{f:.2f} kHz")
                    + ("  (map still)" if still > 0.6 else "  (partly still)" if still > 0.05 else ""),
                    fontsize=8.5, color=INK, pad=2)
        for sp in a.spines.values():
            sp.set_color("#bbbbbb"); sp.set_linewidth(0.6)
    cb = fig.colorbar(im, ax=axs, shrink=0.6, pad=0.01)
    cb.set_label(label)
    fig.suptitle(title, fontsize=10.5, x=0.01, ha="left", color=INK)
    fig.savefig(path, dpi=120)
    plt.close(fig)


def one(d: Path):
    m, rows = maps(d)
    if not rows:
        print(f"{d.name}: no complete carrier block - skipped")
        return
    a = m["args"]
    what = ("CONTROL, nothing transmitted" if a.get("no_tx") else
            ("MSP430 board, level " + str(m.get("tx_level")) if m.get("board") == "msp" else "Teensy board")
            + (f", {a['current_ma']:g} mA" if a.get("current_ma") else ""))
    head = f"OnePlus map, {d.name}" + (f" (site {a['site']})" if a.get("site") else "") + f" - {what}: "
    note = f"Each panel = the whole 38 x 54 map\nfor one carrier ({a['reps']} x {a['block']:g} s ON)."
    grid(rows, 1, LogNorm(1, 700), "Blues", "frame-to-frame change (counts rms, log scale)",
         head + "how much each node changes from frame to frame while the carrier is ON",
         note + "\nGrey = node did not change at all.", d / "map_change_by_carrier.png", True)
    grid(rows, 2, SymLogNorm(3, vmin=-170, vmax=170, base=10), "RdBu_r", "mean ON minus mean OFF (counts)",
         head + "shift of the map level, carrier ON minus carrier OFF",
         note + "\nON mean minus OFF mean; where the\nmap stood still in OFF, OFF is one\nfrozen frame.",
         d / "map_shift_by_carrier.png", False)
    pk = max(rows, key=lambda r: r[1].max())
    print(f"{d.name:38s} {len(rows):3d} carriers {rows[0][0]:.3g}-{rows[-1][0]:.3g} kHz; largest node change "
          f"{pk[1].max():.0f} counts rms at {pk[0]:.4g} kHz; still in ON at {sum(r[3] == 1 for r in rows)} carriers")


def main():
    dirs = [Path(p) for p in sys.argv[1:]] or sorted(p.parent for p in RUNS.glob("*/frames.npz"))
    for d in dirs:
        one(d)


if __name__ == "__main__":
    main()
