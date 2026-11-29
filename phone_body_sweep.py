#!/usr/bin/env python3
"""Shared through-body carrier sweep for phones whose touch map is streamed over root adb (OnePlus 8 Pro, Pixel 4,
Pixel 6, ...): TeensyTRX (AD9833) -> body -> finger -> phone touch panel. Each phone has a thin script in its own
folder that fills in a Phone (its MatrixStream reader, grid size, default block) and calls main(phone).

Experiment and analysis = the OnePlus Pad sweep (oneplus_body_sweep.py, imported unchanged): per carrier `--reps` x
(`--block` s ON, `--block` s OFF) while the delta map is streamed, then per node a level z and a frame-to-frame noise
dB score. Additions here:
  * person-connected runs need --current-ma, checked at every carrier against the IEC 60601-1 type-BF patient-current
    limit (0.1 mA up to 1 kHz, x f/1 kHz above, 10 mA from 100 kHz); --phantom skips it when no person is connected.
    With the 1 mA network only carriers above 10 kHz pass; 100 Hz-10 kHz needs <= 0.1 mA (or a separate low-band run).
  * the phone model is checked before anything is transmitted (the right phone, root, screen on).
  * `response RUN [--control CTL]`: response = max frame-to-frame noise rise over nodes [dB] vs carrier, the control's
    curve in grey, only carriers with both ON blocks recorded (OnePlus 8 Pro 2026-11-14: the level score flagged
    finger-pressure drift as responses in a no-TX control; the noise score did not).
  * --board msp (2026-11-27): the MSP430 transmitter board (MSP-EXP430FR5994 + ADG729, firmware MspTRX, driver
    maxtouch-screen-main/msp_tx.py) instead of the TeensyTRX. Its carrier is a 3.3 Vpp SQUARE wave at 16 MHz / N, so
    every requested carrier becomes the nearest N (requests that land on the same N are sent once), the frequency
    stored is the one really sent (from the board's clock, measured against its crystal when the run starts), and a
    response at a carrier f can also come from its harmonics 3f, 5f, ... (1/3, 1/5 of the level).
  * `activity RUN [--control CTL]`: response = how much the map moves from frame to frame in the ON blocks (figure
    map_activity.png, numbers map_activity.json) - the measure for the OnePlus Pad, drawn there after every run.
  * --tx-level 1A|2A|3A: the ADG729 switch every carrier step goes through (default 1A, the word older runs sent).
"""

from __future__ import annotations

import argparse
import datetime
import json
import signal
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

HERE = Path(__file__).resolve().parent
for p in (HERE, HERE.parent / "maxtouch-screen-main"):
    if str(p) not in sys.path:
        sys.path.append(str(p))
import oneplus_body_sweep as SW                         # noqa: E402  schedule + clock + analysis (unchanged)

DEFAULT_CARRIERS = "log:100:500e3:10%"


@dataclass
class Phone:
    name: str                                           # "Pixel 6"
    panel: str                                          # "STM FTM5, 16 x 34"
    rows: int
    cols: int
    stream: Callable                                    # stream(adb) -> object with read(), last_device_ts_ms, close()
    read_once: Callable                                 # read_once(adb) -> (rows, cols) array; root/screen check
    resolve_serial: Callable                            # resolve_serial(adb_exe, requested) -> serial
    model_ok: Callable[[str], bool]                     # model_ok("getprop model + device") -> True for this phone
    out_dir: Path
    fps_note: str                                       # "~3.1 frames/s"
    default_block: float = 2.0
    default_min_blob: int = 2
    min_blob_note: str = ""
    script: str = ""
    to_screen: Callable | None = None                   # (r, c) on the stored grid -> (row, col, rows, cols) as held
    activity: bool = False                              # the map stands still without a carrier (OnePlus Pad):
                                                        # also draw the map-activity response after a run
    baseline_frames: int = 0                            # > 0: the map is raw (STM FTS stm_fts_cmd 13) -> subtract a
                                                        # finger-off baseline (median of this many frames), as the
                                                        # phone folder's own monitor does


def iec_limit_ma(f_hz: float) -> float:
    """IEC 60601-1 patient (auxiliary) current limit, type BF, normal condition: 0.1 mA up to 1 kHz, x f/1 kHz above,
    at most 10 mA (reached at 100 kHz)"""
    return min(10.0, 0.1 * max(1.0, f_hz / 1e3))


def check_current(carriers_hz, current_ma):
    """refuse a person-connected run if any carrier's limit is below the declared (nominal) current"""
    bad = [f for f in carriers_hz if current_ma > iec_limit_ma(f) + 1e-12]
    if bad:
        f_ok = current_ma / 0.1 * 1e3
        raise SystemExit(
            f"--current-ma {current_ma:g} exceeds the IEC 60601-1 patient-current limit (type BF) at "
            f"{len(bad)} carrier(s), {min(bad):.2f}-{max(bad):.2f} Hz (limit {iec_limit_ma(min(bad)):.4g} mA at "
            f"{min(bad):.2f} Hz). Either start the sweep above {f_ok:.0f} Hz (AD9833 frequencies land slightly off) "
            f"with this setting, or lower the current network to <= {min(iec_limit_ma(f) for f in carriers_hz):.2g} mA "
            "for the full range. Nothing was transmitted.")


def take_baseline(phone: Phone, adb, n: int) -> np.ndarray:
    """median of n frames read with nothing on the screen (the raw map's per-node offsets)"""
    stream = phone.stream(adb)
    try:
        B = np.array([stream.read(timeout=8.0) for _ in range(n)], float)
    finally:
        stream.close()
    return np.median(B, axis=0)


def record(phone: Phone, adb, lead_s, total_s, tail_s, start_tx, schedule_at, baseline=None):
    """lead with the transmitter off, start it, read total_s + tail_s (as oneplus_body_sweep.record); with a baseline
    the stored frames are raw - baseline (raw frames returned too)"""
    stream = phone.stream(adb)
    frames, t_dev, t_host, raws = [], [], [], []
    t0 = time.time()
    t_first = None
    last, n_last = t0, 0
    try:
        while True:
            now = time.time()
            if t_first is None and now - t0 >= lead_s:
                t_first = start_tx()
                print(f"\n  >>> schedule started (first block at +{t_first - now:.3f} s), "
                      f"{total_s:.0f} s + {tail_s:.0f} s tail\n", flush=True)
            if t_first is not None and now >= t_first + total_s + tail_s:
                break
            try:
                m = stream.read(timeout=8.0)
            except (TimeoutError, RuntimeError) as e:
                print(f"\n  ! {phone.name} stream stopped ({e}) - keeping the frames so far (screen off?)")
                break
            if baseline is not None:
                raws.append(m.astype(np.int16))
                m = np.round(m - baseline)
            frames.append(m.astype(np.int16))
            t_host.append(time.time())
            t_dev.append(stream.last_device_ts_ms if stream.last_device_ts_ms is not None else -1)
            if now - last >= 1.0 and len(frames) > n_last + 2:
                F = np.array(frames[n_last:], float)
                d = np.abs(np.diff(F, axis=0)).max(axis=0)
                r, c = np.unravel_index(int(np.argmax(d)), d.shape)
                rate = (len(frames) - n_last) / (now - last)
                what = schedule_at(now - t_first) if t_first else "lead (TX off)"
                tr, tc = np.unravel_index(int(np.argmax(np.abs(F[-1]))), F[-1].shape)
                where = f"r{tr}c{tc}"
                if phone.to_screen:
                    sr, sc, nr, nc = phone.to_screen(tr, tc)
                    where = f"screen row {sr}/{nr} col {sc}/{nc}"
                print(f"  {now - t0:6.1f} s  {rate:4.1f} fps  touch max {np.abs(F[-1]).max():5.0f} at {where}   "
                      f"max |step| {d.max():5.0f} at r{r}c{c}   TX: {what}", flush=True)
                last, n_last = now, len(frames)
    except KeyboardInterrupt:
        print("  stopped (Ctrl+C)")
    finally:
        stream.close()
    return (np.array(frames, np.int16).reshape(-1, phone.rows, phone.cols), np.array(t_dev, float) / 1e3,
            np.array(t_host, float), t_first, stream.skipped_frames,
            np.array(raws, np.int16).reshape(-1, phone.rows, phone.cols) if baseline is not None else None)


# ================================================================ response figure
def response_curve(d: Path):
    """carriers with both ON blocks recorded -> (Hz, max noise dB over nodes, largest connected blob >= 6 dB)"""
    s = np.load(d / "scores.npz")
    res = json.loads((d / "result.json").read_text())
    reps = json.loads((d / "meta.json").read_text())["args"]["reps"]
    keep = [i for i, r in enumerate(res["carriers"]) if r.get("reps_used") == reps]
    N = s["NDB"]
    return (s["carriers"][keep], N[keep].reshape(len(keep), -1).max(1),
            [SW.largest_blob(N[i] >= 6) for i in keep], len(res["carriers"]) - len(keep))


def response_plot(d: Path, control: Path | None, title: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    f, y, blob, missing = response_curve(d)
    meta = json.loads((d / "meta.json").read_text())
    ink, muted, blue, grey = "#1f2328", "#5f6670", "#2a78d6", "#9aa0a6"
    fig, ax = plt.subplots(figsize=(10, 5.2))
    lo = min(f.min(), 100.0) if len(f) else 100.0
    hi = max(f.max(), 500e3) if len(f) else 500e3
    ymax = max(12.0, float(np.max(y)) + 2 if len(y) else 12.0)
    if control is not None:
        fc, yc, _, _ = response_curve(control)
        cmax = float(yc.max())
        ax.axhline(cmax, color=muted, lw=1, ls="--", zorder=1)
        ax.text(lo * 1.05, cmax + 0.2, f"control maximum {cmax:.1f} dB", fontsize=9, color=muted, va="bottom")
        ax.plot(fc, yc, color=grey, lw=1.5, marker="o", ms=4, zorder=2,
                label=f"control: finger on, nothing transmitted ({control.name})")
        ymax = max(ymax, cmax + 2)
    cur = meta["args"].get("current_ma")
    lab = f"{d.name}: {'nothing transmitted' if meta['args'].get('no_tx') else 'through body'}" + \
          (f", {cur:g} mA" if cur else "")
    ax.plot(f, y, color=blue, lw=2, marker="o", ms=7, mec="white", mew=1.2, zorder=3, label=lab)
    if len(y):
        k = int(np.argmax(y))
        ax.annotate(f"{f[k] / 1e3:.3g} kHz: {y[k]:.1f} dB, {blob[k]} connected nodes >= 6 dB", (f[k], y[k]),
                    xytext=(0, 12), textcoords="offset points", ha="center", fontsize=9, color=ink)
    ax.set_xscale("log"); SW.hz_axis(ax, lo, hi); ax.set_xlim(lo / 1.2, hi * 1.2); ax.set_ylim(0, ymax)
    ax.set_xlabel("carrier frequency [Hz]", color=ink)
    ax.set_ylabel("response: max frame-to-frame noise rise,\nON vs OFF, over nodes [dB]", color=ink)
    ax.grid(axis="y", color="#e3e6ea", lw=0.8); ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.legend(frameon=False, fontsize=9, loc="lower left")
    ax.set_title(title + (f"  ({missing} carrier(s) not fully recorded, left out)" if missing else ""),
                 fontsize=10, color=ink)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(d / f"response_vs_frequency.{ext}", dpi=160)
    plt.close(fig)
    print(f"saved {d / 'response_vs_frequency.png'}")


# ================================================================ main
# ================================================================ map activity (OnePlus Pad)
def activity_curve(d: Path):
    """per carrier: how much the map moves from frame to frame while the carrier is ON and while it is OFF.
    -> [dict(f, on, off, on_changed, off_changed, pairs_on, pairs_off)]: on / off = rms frame-to-frame change of a
    node [counts], the MEDIAN over the panel's nodes (a moving finger changes a few nodes by hundreds of counts and
    would dominate a mean; with the median the 2026-11-14 hand run reads as it did then, ~2 counts where the Pad
    responds), *_changed = share of frame pairs in which any node changed. For a panel whose debug map stands
    still without a carrier (OnePlus Pad, 2026-11-14: 99 % of control frames identical to the one before) this is
    the response; the level / noise scores of the shared analysis read ~nothing there."""
    z = np.load(d / "frames.npz")
    F, t = z["F"].astype(float), z["t"]
    m = json.loads((d / "meta.json").read_text())
    t0, b = m["t_first"], m["args"]["block"]
    D = np.diff(F, axis=0).reshape(len(F) - 1, -1)
    ch = (D != 0).any(axis=1)

    def level(i):
        return float(np.median(np.sqrt((D[i] ** 2).mean(axis=0))))
    rows = []
    for ci, f in enumerate(m["carriers_hz_actual"]):
        acc = {"on": [], "off": []}
        for bl in m["blocks"]:
            if bl["carrier"] != ci:
                continue
            for key, a0 in (("on", bl["on"]), ("off", bl["off"])):
                lo, hi = t0 + a0 + SW.GUARD_START_S, t0 + a0 + b - SW.GUARD_END_S
                acc[key].append(np.where((t[:-1] >= lo) & (t[1:] <= hi))[0])       # pairs with both frames inside
        on, off = np.concatenate(acc["on"]), np.concatenate(acc["off"])
        if len(on) == 0 or len(off) == 0:
            continue                                                               # not recorded
        rows.append(dict(f=float(f), on=level(on), off=level(off),
                         on_changed=float(ch[on].mean()), off_changed=float(ch[off].mean()),
                         pairs_on=int(len(on)), pairs_off=int(len(off))))
    return rows


def activity_plot(d: Path, control: Path | None, title: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = activity_curve(d)
    if not rows:
        print("  no carrier with frames in both its ON and OFF blocks - no activity figure")
        return
    crow = activity_curve(control) if control else None
    f = np.array([r["f"] for r in rows])
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(10.5, 6.0), sharex=True, constrained_layout=True)
    if crow:
        cf = np.array([r["f"] for r in crow])
        a1.plot(cf, [r["on"] for r in crow], color="0.6", lw=1.0, marker="o", ms=2.5, label=f"control {control.name} (no TX)")
        a2.plot(cf, [r["on_changed"] for r in crow], color="0.6", lw=1.0, marker="o", ms=2.5)
    a1.plot(f, [r["off"] for r in rows], color="#888888", lw=0.9, ls="--", label="carrier OFF blocks")
    a1.plot(f, [r["on"] for r in rows], color="#0072B2", lw=1.4, marker="o", ms=3.5, label="carrier ON blocks")
    a2.plot(f, [r["off_changed"] for r in rows], color="#888888", lw=0.9, ls="--")
    a2.plot(f, [r["on_changed"] for r in rows], color="#0072B2", lw=1.4, marker="o", ms=3.5)
    a1.set_ylabel("map activity: rms frame-to-frame\nchange of a node [counts], median node")
    a2.set_ylabel("share of frames that changed")
    a2.set_ylim(-0.03, 1.03)
    a2.set_xscale("log")
    SW.hz_axis(a2, f.min(), f.max())
    a2.set_xlabel("carrier frequency")
    for ax in (a1, a2):
        ax.grid(alpha=0.25, which="both")
    a1.legend(fontsize=8, loc="upper left")
    m = json.loads((d / "meta.json").read_text())
    board = {"msp": f"MSP430 board (square wave), switch {m.get('tx_level')}", None: "TeensyTRX"}.get(
        m.get("board") if m.get("board") == "msp" else None)
    a1.set_title(f"{title} - {d.name}: map activity per carrier ({len(rows)} carriers, {board})", fontsize=10, loc="left")
    fig.savefig(d / "map_activity.png", dpi=140)
    fig.savefig(d / "map_activity.pdf")
    plt.close(fig)
    (d / "map_activity.json").write_text(json.dumps(dict(run=d.name, control=control.name if control else None,
                                                         carriers=rows, control_carriers=crow), indent=1))
    best = sorted(rows, key=lambda r: -r["on"])[:5]
    print("  map activity (rms frame-to-frame change, median node; ON / OFF blocks): strongest "
          + ", ".join(f"{r['f'] / 1e3:.1f} kHz {r['on']:.2f} / {r['off']:.2f}" for r in best))
    print(f"saved {d / 'map_activity.png'}")


# ================================================================ transmitter boards
MSP_R = {"1A": 820.0, "2A": 1400.0, "3A": 2800.0}       # series resistor behind each switch on the MSP430 board [Ohm]
MSP_VPP = 3.3


def tx_module(board):
    """the driver module of the board: the same calls (open_configured, GO_DELAY_MS, upload, go) on both"""
    if board == "msp":
        import msp_tx as M
    else:
        import stent_tx as M
    return M


def plan_sweep(carriers, block, reps, board, smclk=None):
    """-> dict(asked, actual, n, segs, blocks, total, dropped, merged): what the board really sends for a carrier list.
    teensy: AD9833 frequencies (as before). msp: 16 MHz / N from the clock `smclk` (None = nominal 16 MHz); a request
    outside 16 MHz / N is dropped, requests landing on an N already used are merged into the first one."""
    if board != "msp":
        actual = [SW.ad9833_hz(f) for f in carriers]
        segs, blocks = SW.build_schedule(actual, block, reps)
        asked, ns, dropped, merged = list(carriers), None, [], []
    else:
        import msp_tx as MTX
        clk = float(smclk or MTX.SMCLK_NOM)
        asked, actual, ns, dropped, merged = [], [], [], [], []
        for f in carriers:
            n, hz = MTX.carrier(f, clk)
            if not n:
                dropped.append(f)
            elif n in ns:
                merged.append(f)
            else:
                asked.append(f), actual.append(hz), ns.append(n)
        segs, blocks = SW.build_schedule(asked, block, reps)   # the firmware turns each request into the same N
    total = blocks[-1]["off"] + block if blocks else 0.0
    return dict(asked=asked, actual=actual, n=ns, segs=segs, blocks=blocks, total=total, dropped=dropped, merged=merged)


def main(phone: Phone) -> int:
    ap = argparse.ArgumentParser(description=f"TeensyTRX -> body -> {phone.name} carrier sweep")
    ap.add_argument("mode", choices=("run", "analyse", "plan", "response", "activity"))
    ap.add_argument("dir", nargs="?", help="analyse / response / activity: the run folder")
    ap.add_argument("--control", help="response / activity: a no-TX control run folder drawn in grey")
    ap.add_argument("--carriers", default=DEFAULT_CARRIERS,
                    help="log:F0:F1:STEP%% | lin:F0:F1:STEP | f1,f2,... (default log:100:500e3:10%%)")
    ap.add_argument("--block", type=float, default=phone.default_block,
                    help=f"ON and OFF block length [s] (default {phone.default_block:g}; {phone.name} {phone.fps_note})")
    ap.add_argument("--reps", type=int, help="ON/OFF pairs per carrier (default 2; 1 with --quick)")
    ap.add_argument("--quick", action="store_true",
                    help="basic sweep, half the time: 1 ON/OFF pair per carrier, same 10 %% steps and range (simulation: "
                         "no false carriers; weak 12-count responses found 4-5/6 instead of 6/6)")
    ap.add_argument("--lead", type=float, default=10.0, help="TX-off recording before the schedule [s]")
    ap.add_argument("--tail", type=float, default=4.0, help="recording after the schedule [s]")
    ap.add_argument("--wave", default="square", choices=("square", "sine"))
    ap.add_argument("--port", help="transmitter serial port (default: first Teensy; --board msp: the Teensy relay, "
                    "else the LaunchPad's Application UART)")
    ap.add_argument("--board", default="teensy", choices=("teensy", "msp"),
                    help="transmitter: teensy = TeensyTRX with the AD9833 (default), msp = the MSP430 board (MspTRX)")
    ap.add_argument("--tx-level", default="1A", choices=("1A", "2A", "3A"),
                    help="ADG729 switch of every carrier step (default 1A = the largest level)")
    ap.add_argument("--serial", help=f"adb serial of the {phone.name} (default: auto)")
    ap.add_argument("--adb", help="adb path")
    ap.add_argument("--no-tx", action="store_true", help="control run: same timing, nothing transmitted")
    ap.add_argument("--label", default="sweep")
    ap.add_argument("--site", default="", help="e.g. hand2finger (recorded)")
    ap.add_argument("--current", default="", help="current / network setting as set on the bench (recorded)")
    ap.add_argument("--current-ma", type=float, help="nominal current of the network [mA]; required for a person-"
                    "connected run, checked against the IEC 60601-1 limit at every carrier")
    ap.add_argument("--phantom", action="store_true", help="no person connected (saline/agar phantom): no current check")
    ap.add_argument("--note", default="")
    ap.add_argument("--jump", type=float, default=50.0, help="frame-to-frame step [counts] counted as a touch jump")
    ap.add_argument("--min-blob", type=int, default=phone.default_min_blob,
                    help=f"connected nodes a response must cover (default {phone.default_min_blob}{phone.min_blob_note})")
    ap.add_argument("--yes", action="store_true", help="skip the Enter prompt")
    a = ap.parse_args()

    if a.reps is None:
        a.reps = 1 if a.quick else 2
    if a.mode in ("analyse", "response", "activity"):
        if not a.dir:
            ap.error(f"{a.mode} needs the run folder")
        if a.mode == "analyse":
            SW.analyse(Path(a.dir), a.jump)
        elif a.mode == "activity":
            activity_plot(Path(a.dir), Path(a.control) if a.control else None, f"{phone.name} through-body sweep")
        else:
            response_plot(Path(a.dir), Path(a.control) if a.control else None, f"{phone.name} through-body sweep")
        return 0

    STX = tx_module(a.board)
    import stent_tx as SCH                      # schedule words: the same on both boards
    level = SCH.LEVELS[a.tx_level]
    if a.board == "msp" and a.wave != "square":
        ap.error("--board msp sends a square wave only")

    def show(pl, clock_note=""):
        """print a plan and check that the board can hold it"""
        if not pl["actual"]:
            raise SystemExit("no carrier of this list can be sent by the board")
        actual, total = pl["actual"], pl["total"]
        print(f"{len(actual)} carriers {min(actual) / 1e3:.2f}-{max(actual) / 1e3:.2f} kHz, {a.reps} x ({a.block:g} s ON, "
              f"{a.block:g} s OFF) each: schedule {total:.0f} s, run {a.lead + total + a.tail:.0f} s "
              f"({(a.lead + total + a.tail) / 60:.1f} min); {phone.name} map {phone.rows} x {phone.cols}, {phone.fps_note}")
        if a.board == "msp":
            step = max(abs(x / y - 1) for x, y in zip(actual[1:], actual[:-1])) if len(actual) > 1 else 0.0
            print(f"  MSP430 board, switch {a.tx_level}: square wave, 16 MHz / N{clock_note}; N = {max(pl['n'])}..{min(pl['n'])}"
                  f", largest step between neighbours {100 * step:.1f} %")
            if pl["merged"]:
                print(f"  {len(pl['merged'])} of the requested carriers fall on an N already used and are sent once "
                      f"({min(pl['merged']) / 1e3:.1f}-{max(pl['merged']) / 1e3:.1f} kHz: the grid is coarser than the list there)")
            if pl["dropped"]:
                print(f"  {len(pl['dropped'])} requested carriers are outside 16 MHz / N (about 1 kHz-2 MHz) and are left "
                      f"out: {min(pl['dropped']):g}-{max(pl['dropped']):g} Hz")
            if len(actual) > 127:
                raise SystemExit(f"{len(actual)} different carriers: the MSP430 board holds 127 per schedule - use larger "
                                 "steps or split the range into two runs")
            r = MSP_R[a.tx_level]
            print(f"  current at {a.tx_level}: {MSP_VPP} Vpp / ({r:g} Ohm + load) = {1e3 * MSP_VPP / (r + 500):.2f} mApp into 500 "
                  f"Ohm, at most {1e3 * MSP_VPP / r:.2f} mApp into a short")
        elif a.tx_level != "1A":
            print(f"  switch {a.tx_level}: needs the ask2 firmware; the level is below the 1A sweeps (not comparable in dB)")
        SCH.to_schedule(pl["segs"], level)      # raises if the board cannot hold it
        lim = min(iec_limit_ma(f) for f in actual)
        print(f"IEC 60601-1 (type BF) patient-current limit over this range: >= {lim:.2g} mA "
              f"(lowest carrier {min(actual):.0f} Hz)")

    carriers = SW.parse_carriers(a.carriers)
    pl = plan_sweep(carriers, a.block, a.reps, a.board)
    show(pl, " (nominal clock - the run uses the board's measured clock, a few % off)" if a.board == "msp" else "")
    carriers, actual, segs, blocks, total = pl["asked"], pl["actual"], pl["segs"], pl["blocks"], pl["total"]
    if a.mode == "plan":
        if a.current_ma is not None:
            check_current(actual, a.current_ma)
            print(f"  {a.current_ma:g} mA is within the limit at every carrier")
        return 0
    if not a.no_tx and not a.phantom:
        if a.current_ma is None:
            raise SystemExit("person-connected run: give --current-ma (the network's nominal current) so it can be "
                             "checked against the limit at every carrier; --phantom if no person is connected")
        check_current(actual, a.current_ma)

    def schedule_at(s):
        if s < 0 or s >= total:
            return "off (schedule done)" if s >= total else "off"
        bl = blocks[min(int(s // (2 * a.block)), len(blocks) - 1)]
        return f"{actual[bl['carrier']] / 1e3:8.2f} kHz {'ON ' if (s - bl['on']) < a.block else 'off'} (rep {bl['rep'] + 1})"

    exe = SW.find_adb(a.adb)
    serial = phone.resolve_serial(exe, a.serial)
    if not serial:
        raise SystemExit(f"no adb device online - plug in the {phone.name}, unlock it, accept USB debugging")
    adb = SW.Adb(exe, serial)
    model = adb.shell("getprop ro.product.model").strip()
    device = adb.shell("getprop ro.product.device").strip()
    if not phone.model_ok(f"{model} {device}"):
        raise SystemExit(f"{serial} is a {model} ({device}), not a {phone.name} - pass --serial. Nothing was transmitted.")
    grid = phone.read_once(adb)                 # root + screen-on check before anything is transmitted
    print(f"{phone.name} ({model}, {serial}): delta map {grid.shape[0]} x {grid.shape[1]} readable (root ok, screen on)")
    tx = tx_info = None
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(1))
    try:
        if a.no_tx:
            start_tx = lambda: time.time() + STX.GO_DELAY_MS / 1e3
            print("CONTROL run: nothing is transmitted.")
        else:
            tx, tx_info = STX.open_configured(a)
            print(f"Transmitter: {tx_info['line']}  ({tx.port}, wave {a.wave})")
            if a.board == "msp":                # the carriers really sent follow from the board's own clock
                if not tx_info["line"].startswith("MspTRX"):
                    raise SystemExit("--board msp: the board on this port is not MspTRX. Nothing was transmitted.")
                ck = tx_info["clock"]
                if not ck["measured"]:
                    print("  ! the board could not measure its clock (crystal?): carriers are nominal, up to 3.5 % off")
                pl = plan_sweep(SW.parse_carriers(a.carriers), a.block, a.reps, "msp", ck["smclk_hz"])
                show(pl, f" (clock {ck['smclk_hz']:.0f} Hz, {'measured' if ck['measured'] else 'NOT measured'})")
                carriers, actual, segs, blocks, total = pl["asked"], pl["actual"], pl["segs"], pl["blocks"], pl["total"]
                if not a.phantom:
                    check_current(actual, a.current_ma)
            elif "TeensyTRX" not in tx_info["line"]:
                raise SystemExit("the board on this port is not a TeensyTRX (the MSP430 board? then --board msp). "
                                 "Nothing was transmitted.")
            print(f"  uploaded: {tx.upload(segs, level)}")
            if a.board == "msp":                # 2026-11-28: without this the board's 'off' blocks keep about -36 dB of
                try:                            # carrier at the electrode (the Pad's map kept running in them)
                    tx.offmode(1)
                    tx_info["off_blocks"] = "carrier off the pin (offmode 1)"
                    print("  off blocks: carrier off the pin (offmode 1)")
                except Exception as e:
                    raise SystemExit(f"this MspTRX firmware has no 'offmode' ({e}): its off blocks would keep about "
                                     "-36 dB of carrier - flash the current firmware/MspTRX. Nothing was transmitted.")
            start_tx = lambda: tx.go()[0]
        baseline = None
        if phone.baseline_frames:
            if not a.yes:
                input(f"BASELINE: lift your finger OFF the {phone.name} screen (screen on, nothing touching it), "
                      "then press Enter ")
            baseline = take_baseline(phone, adb, phone.baseline_frames)
            print(f"  baseline = median of {phone.baseline_frames} finger-off frames (per-node offsets "
                  f"{baseline.min():.0f}..{baseline.max():.0f}); frames are stored as raw - baseline")
        print(f"Finger on the {phone.name} screen and keep it still until the run ends (screen stays ON); the "
              f"transmitter is OFF during the {a.lead:g} s lead.")
        if not a.yes:
            input("Finger ON now, then press Enter to start recording (Ctrl+C to cancel) ")
        off0 = SW.clock_offset(adb)
        F, t_dev, t_host, t_first, skipped, F_raw = record(phone, adb, a.lead, total, a.tail, start_tx, schedule_at,
                                                           baseline)
        off1 = SW.clock_offset(adb)
    finally:
        if tx:
            tx.close()                          # 'off'
    if len(F) < 20:
        print("too few frames recorded")
        return 1
    off = 0.5 * (off0["offset_s"] + off1["offset_s"])
    good = t_dev > 0
    t = np.where(good, t_dev - off, t_host)     # device frame stamps on the host clock
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    d = phone.out_dir / f"{a.label}_{stamp}"
    d.mkdir(parents=True, exist_ok=True)
    extra = dict(F_raw=F_raw, baseline=baseline) if baseline is not None else {}
    np.savez_compressed(d / "frames.npz", F=F, t=t, t_host=t_host, t_dev=t_dev, **extra)
    meta = dict(args=vars(a), pad_model=model, device=f"{phone.name} ({phone.panel})", product_device=device,
                map=("raw stm_fts_cmd 13 frame minus a finger-off baseline (median of "
                     f"{phone.baseline_frames} frames; F_raw / baseline in frames.npz)") if baseline is not None
                else "controller delta map",
                adb_serial=serial, carriers_hz_requested=carriers, carriers_hz_actual=actual, blocks=blocks,
                schedule_s=total, t_first=t_first, clock_offset_start=off0, clock_offset_end=off1,
                clock_offset_used_s=off, frames_without_device_stamp=int((~good).sum()), skipped_frames=skipped,
                tx=tx_info, board=a.board, tx_level=a.tx_level, carrier_n=pl["n"],
                carriers_merged_hz=pl["merged"], carriers_dropped_hz=pl["dropped"],
                smclk_hz=(tx_info or {}).get("clock", {}).get("smclk_hz") if a.board == "msp" else None, guard_s=dict(start=SW.GUARD_START_S, end=SW.GUARD_END_S), source="delta",
                recorded_at=stamp, script=phone.script)
    (d / "meta.json").write_text(json.dumps(meta, indent=1))
    print(f"saved {d}")
    SW.analyse(d)
    if t_first is None or t[-1] < t_first + total:
        print(f"  ! the recording ended {max(0.0, t_first + total - t[-1]) if t_first else total:.0f} s before the "
              "schedule did - carriers after that have no data (response figure leaves them out)")
    response_plot(d, None, f"{phone.name} through-body sweep")
    if phone.activity:
        activity_plot(d, None, f"{phone.name} through-body sweep")
    return 0
