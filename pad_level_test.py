#!/usr/bin/env python3
"""
Can the OnePlus Pad tell carrier LEVELS apart (multi-level ASK), or only carrier / no carrier?   (2026-11-28)

The test: ONE carrier (default 184 kHz, the one chosen for the Pad's on / off keying), sent by the MSP430 board
(MspTRX) in blocks of --block s, each block at one of the board's four switch settings, in shuffled order (every
round holds each setting once; order from --seed, stored):
     level 0  max   switch 1A, 820 Ohm        level 2  min   switch 3A, 2.8 kOhm
     level 1  mid   switch 2A, 1.4 kOhm       level 3  zero  switch on VREF: the carrier keeps running on P1.3, about
                                                             -36 dB is left at E+ (this board's 'off' in OOK / ASK)
The lead before the schedule and the tail after it are recorded with the carrier really off (P1.3 high-impedance):
'none'. Before the schedule the tool measures the four levels at the board's receive pin (A12 = E+), electrodes in
place, exactly as msp_trx_ber.py 'levels' does - so the result says how many dB apart the levels REALLY were in this
set-up. The three resistors only give different levels into a low-impedance load (body, agar); in direct contact
they collapse (2026-11-28: 0 / 0 / -1.2 dB) and the test then says nothing about ASK - the tool warns.

   python pad_level_test.py plan  [--carrier 184e3] [--block 2] [--rounds 12]
   python pad_level_test.py run   --label <name> --site <site> --current-ma 2.5        (the user runs it; ~2 min)
   python pad_level_test.py analyse data_oneplus/level_test/<run folder>

What is measured per block (frames from +0.35 s after the block's start to 0.10 s before its end, as the sweeps):
   changed    share of frame pairs in which any node of the map changed            (the Pad's on / off response)
   activity   rms frame-to-frame change of a node, median over the nodes [counts]  (phone_body_sweep.activity_curve)
   map_rms    rms of the map over its nodes, mean over the block's frames [counts]
   map_p99    99th percentile of |map value|, mean over the block's frames [counts]  (the strongest nodes)
What is asked of them:
   - per feature and pair of levels: AUC (probability that a block of the stronger level reads higher; 0.5 = no
     information, 1 = always) and d' (difference of the means in pooled standard deviations)
   - a 3-level decision (max / mid / min, the three levels a 4-ASK symbol needs besides zero): every block is left out
     in turn and given the level whose mean (all four features, each scaled by its spread) is nearest. Accuracy against
     chance (1/3) with a permutation test (levels shuffled within the rounds, 2000 times).
   - the same for on / off: max against zero, and max against none.
Verdict rule (fixed before any recording): "levels not told apart" when the 3-level accuracy is not above chance at
p < 0.05 AND no feature separates two neighbouring levels that are >= 1.5 dB apart at A12 with AUC >= 0.85 in either
direction (stronger level reads higher, or lower). The verdict covers only the level range measured at A12 in that
run. Checked without hardware against the MspTRX simulation and two made-up tablets (2026-11-28): one whose map
only runs / stands still -> "not told apart" (12 % of blocks, chance 33 %), one whose activity follows the level ->
"told apart" (100 %).

Output: data_oneplus/level_test/<label>_<time>/  frames.npz, meta.json, level_test.json, level_test.png / .pdf
"""
from __future__ import annotations

import argparse
import datetime
import json
import signal
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pad_body_sweep as PAD                    # noqa: E402
import phone_body_sweep as PS                   # noqa: E402  (record, check_current; puts maxtouch-screen-main on the path)
SW = PS.SW
OUT = HERE / "data_oneplus" / "level_test"
NAMES = ("max", "mid", "min", "zero")
SWITCH = ("1A, 820 Ohm", "2A, 1.4 kOhm", "3A, 2.8 kOhm", "VREF, carrier still on P1.3")
FEATURES = ("changed", "activity", "map_rms", "map_p99")
FEATURE_LABEL = dict(changed="Share of frames changed", activity="Map activity (counts)",
                     map_rms="Map rms (counts)", map_p99="Map 99th percentile (counts)")
MIN_SPAN_DB = 3.0                               # max - min level at A12 below this: the test says nothing about ASK
NEIGHBOUR_DB = 1.5
AUC_APART = 0.85


# ================================================================ plan
def sequence(rounds, seed):
    """level index of every block: per round each of the four levels once, shuffled"""
    rng = np.random.default_rng(seed)
    return [int(k) for _ in range(rounds) for k in rng.permutation(4)]


def words(seq, carrier_hz):
    import stent_tx as STX
    return [(k << 28) | STX.fword(carrier_hz) for k in seq]


def show_plan(a, n=None, f=None):
    seq = sequence(a.rounds, a.seed)
    total = len(seq) * a.block
    print(f"{len(seq)} blocks of {a.block:g} s = {a.rounds} rounds x 4 levels (max / mid / min / zero, shuffled, seed "
          f"{a.seed}): schedule {total:.0f} s, run {a.lead + total + a.tail:.0f} s; about "
          f"{max(0, int((a.block - SW.GUARD_START_S - SW.GUARD_END_S) * 6.5) - 1)} frame pairs per block at ~6.5 maps/s")
    if n:
        print(f"  carrier {a.carrier:g} Hz -> 16 MHz / {n} = {f:.1f} Hz (square wave, 3.3 Vpp behind the level resistor)")
    print("  level 0 max 820 Ohm: 2.50 mApp into 500 Ohm (at most 4.02 mApp into a short); 1 mid 1.4 k: 1.74; "
          "2 min 2.8 k: 1.00; 3 zero: about -36 dB")
    return seq, total


# ================================================================ run
def measure_levels(tx, MTX, carrier):
    """the four levels at A12, as msp_trx_ber.levels -> dict(db, counts, swing_vpp, off_swing)"""
    fits = []
    try:
        tx.off()
        off = MTX.carrier_fit(*tx.cap(512))
        for k in range(4):
            tx.level(k)
            tx.tone(carrier)
            time.sleep(0.05)
            fits.append(MTX.carrier_fit(*tx.cap(512)))
            tx.off()
    finally:
        try:
            tx.level(0)
        finally:
            tx.off()
    amp = [max(x["amp"], 1e-9) for x in fits]
    return dict(counts=[float(x) for x in amp], db=[float(20 * np.log10(x / amp[0])) for x in amp],
                swing_vpp=[float(x["swing"] * MTX.V_DRIVE / 4095) for x in fits], off_swing_counts=float(off["swing"]),
                mean_counts=float(off["mean"]))


def run(a):
    import msp_tx as MTX
    phone = PAD.PHONE
    n0, f0 = MTX.carrier(a.carrier)
    if not n0:
        raise SystemExit(f"{a.carrier:g} Hz is outside 16 MHz / N")
    seq, total = show_plan(a, n0, f0)
    if not a.phantom:
        if a.current_ma is None:
            raise SystemExit("person-connected run: give --current-ma (2.5 = the board's top level into 500 Ohm) so it "
                             "can be checked against the limit; --phantom if no person is connected")
        PS.check_current([f0], a.current_ma)
    exe = SW.find_adb(a.adb)
    serial = phone.resolve_serial(exe, a.serial)
    if not serial:
        raise SystemExit(f"no adb device online - plug in the {phone.name}, unlock it, accept USB debugging")
    adb = SW.Adb(exe, serial)
    model = adb.shell("getprop ro.product.model").strip()
    device = adb.shell("getprop ro.product.device").strip()
    if not phone.model_ok(f"{model} {device}"):
        raise SystemExit(f"{serial} is a {model} ({device}), not a {phone.name} - pass --serial. Nothing was transmitted.")
    grid = phone.read_once(adb)
    print(f"{phone.name} ({model}, {serial}): delta map {grid.shape[0]} x {grid.shape[1]} readable (root ok, screen on)")
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(1))
    tx = None
    try:
        tx, info = MTX.open_configured(a)
        print(f"Transmitter: {info['line']}")
        if not info["line"].startswith("MspTRX"):
            raise SystemExit("the board on this port is not MspTRX. Nothing was transmitted.")
        if "NOT ANSWERING" in info["line"]:
            raise SystemExit("the ADG729 level switch does not answer. Nothing was transmitted.")
        n, f = tx.carrier(a.carrier)
        if not a.phantom:
            PS.check_current([f], a.current_ma)
        print(f"  carrier 16 MHz / {n} = {f:.1f} Hz (clock {info['clock']['smclk_hz']:.0f} Hz)")
        print(f"Electrodes and finger where they will be in the run: the four levels are measured at the board's "
              f"receive pin first (4 x ~0.3 s of carrier).")
        if not a.yes:
            input("Ready, then press Enter (Ctrl+C to cancel) ")
        lv = measure_levels(tx, MTX, a.carrier)
        for k in range(4):
            print(f"  level {k} {NAMES[k]:4s} ({SWITCH[k]}): {lv['db'][k]:+6.1f} dB   {lv['swing_vpp'][k]:5.3f} Vpp at A12")
        span = lv["db"][0] - lv["db"][2]
        if span < MIN_SPAN_DB:
            print(f"  ** max and min are only {span:.1f} dB apart in this set-up (the three resistors need a "
                  f"low-impedance load): the run can show on / off, but says nothing about ASK levels")
        got = tx.upload_schedule([(int(round(a.block * 1e6)), 1, words(seq, a.carrier))])
        print(f"  uploaded: {got}")
        print(f"Finger on the {phone.name} screen and keep it still until the run ends (screen stays ON); the "
              f"transmitter is OFF during the {a.lead:g} s lead.")
        if not a.yes:
            input("Finger ON now, then press Enter to start recording (Ctrl+C to cancel) ")

        def schedule_at(s):
            if s < 0 or s >= total:
                return "off"
            return f"{f / 1e3:.1f} kHz level {NAMES[seq[min(int(s // a.block), len(seq) - 1)]]}"
        off0 = SW.clock_offset(adb)
        F, t_dev, t_host, t_first, skipped, _ = PS.record(phone, adb, a.lead, total, a.tail, lambda: tx.go()[0],
                                                          schedule_at)
        off1 = SW.clock_offset(adb)
        st = tx.status()
    finally:
        if tx:
            tx.close()                          # 'off'
    if len(F) < 20 or t_first is None:
        print("too few frames recorded")
        return 1
    off = 0.5 * (off0["offset_s"] + off1["offset_s"])
    good = t_dev > 0
    t = np.where(good, t_dev - off, t_host)
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    d = OUT / f"{a.label}_{stamp}"
    d.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(d / "frames.npz", F=F, t=t, t_host=t_host, t_dev=t_dev)
    meta = dict(kind="pad_level_test", args=vars(a), pad_model=model, product_device=device, adb_serial=serial,
                carrier_hz=f, carrier_n=n, smclk_hz=info["clock"]["smclk_hz"], levels=seq, level_names=NAMES,
                block_s=a.block, schedule_s=total, t_first=t_first, lead_s=a.lead, tail_s=a.tail,
                levels_at_a12=lv, clock_offset_used_s=off, frames_without_device_stamp=int((~good).sum()),
                skipped_frames=skipped, tx=info, board_status_after=st.get("line"),
                guard_s=dict(start=SW.GUARD_START_S, end=SW.GUARD_END_S), recorded_at=stamp)
    (d / "meta.json").write_text(json.dumps(meta, indent=1))
    print(f"saved {d}   (board after the run: state {st.get('state')}, events {st.get('events')}, "
          f"failed switch writes {st.get('adg_err')})")
    return analyse(d)


# ================================================================ analysis
def block_features(d: Path):
    """-> rows [dict(level (0-3, 4 = none), round, changed, activity, map_rms, map_p99, pairs)], meta"""
    z = np.load(d / "frames.npz")
    F, t = z["F"].astype(float), z["t"]
    m = json.loads((d / "meta.json").read_text())
    t0, b, g0, g1 = m["t_first"], m["block_s"], m["guard_s"]["start"], m["guard_s"]["end"]
    X = F.reshape(len(F), -1)
    D = np.diff(X, axis=0)

    def feats(lo, hi):
        pr = np.where((t[:-1] >= lo) & (t[1:] <= hi))[0]           # frame pairs with both frames inside
        fr = np.where((t >= lo) & (t <= hi))[0]
        if len(pr) < 2:
            return None
        return dict(changed=float((D[pr] != 0).any(axis=1).mean()),
                    activity=float(np.median(np.sqrt((D[pr] ** 2).mean(axis=0)))),
                    map_rms=float(np.sqrt((X[fr] ** 2).mean(axis=1)).mean()),
                    map_p99=float(np.percentile(np.abs(X[fr]), 99, axis=1).mean()), pairs=int(len(pr)))
    rows = []
    for i, k in enumerate(m["levels"]):
        r = feats(t0 + i * b + g0, t0 + (i + 1) * b - g1)
        if r:
            rows.append(dict(level=int(k), round=i // 4, **r))
    # carrier really off: the lead (in pieces of one block length, ending g1 before the start) and the tail
    k = t0 - g1
    while k - b >= t[0] + g0:
        r = feats(k - b + g0, k)
        if r:
            rows.append(dict(level=4, round=-1, **r))
        k -= b
    end = t0 + len(m["levels"]) * b
    r = feats(end + max(g0, 0.6), end + m.get("tail_s", 4.0))
    if r:
        rows.append(dict(level=4, round=-1, **r))
    return rows, m


def auc(hi, lo):
    """P(a block of `hi` reads higher than one of `lo`), ties count half"""
    hi, lo = np.asarray(hi, float), np.asarray(lo, float)
    if not len(hi) or not len(lo):
        return float("nan")
    return float(((hi[:, None] > lo[None, :]).sum() + 0.5 * (hi[:, None] == lo[None, :]).sum()) / (len(hi) * len(lo)))


def dprime(hi, lo):
    hi, lo = np.asarray(hi, float), np.asarray(lo, float)
    s = np.sqrt(0.5 * (np.var(hi) + np.var(lo)))
    return float((hi.mean() - lo.mean()) / s) if s > 0 else (0.0 if hi.mean() == lo.mean() else float("inf"))


def loo_accuracy(X, y):
    """leave-one-out nearest class mean; features scaled by their spread (a feature with no spread is dropped)"""
    X, y = np.asarray(X, float), np.asarray(y)
    sd = X.std(axis=0)
    X = X[:, sd > 0] / sd[sd > 0]
    if X.shape[1] == 0:
        return 1.0 / len(set(y.tolist()))                         # every block reads the same: pure guessing
    hit = 0.0
    for i in range(len(y)):
        keep = np.arange(len(y)) != i
        cls = sorted(set(y[keep].tolist()))
        dist = np.array([np.linalg.norm(X[i] - X[keep & (y == c)].mean(axis=0)) for c in cls])
        best = np.flatnonzero(dist == dist.min())
        hit += float(np.mean([cls[j] == y[i] for j in best]))    # a tie between classes counts as a guess among them
    return hit / len(y)


def permutation_p(X, y, groups, acc, n=2000, seed=1):
    """share of label shuffles (within the rounds) that decide at least as well"""
    rng = np.random.default_rng(seed)
    y, groups = np.asarray(y), np.asarray(groups)
    ge = 0
    for _ in range(n):
        yp = y.copy()
        for g in set(groups.tolist()):
            idx = np.flatnonzero(groups == g)
            yp[idx] = rng.permutation(y[idx])
        ge += loo_accuracy(X, yp) >= acc - 1e-12
    return (ge + 1) / (n + 1)


def decide(rows, levels):
    sel = [r for r in rows if r["level"] in levels]
    X = [[r[f] for f in FEATURES] for r in sel]
    y = [r["level"] for r in sel]
    acc = loo_accuracy(X, y)
    groups = [0] * len(sel) if 4 in levels else [r["round"] for r in sel]   # 'none' blocks belong to no round
    return dict(levels=[("none" if k == 4 else NAMES[k]) for k in levels], blocks=len(sel), accuracy=acc,
                chance=1.0 / len(levels), p=permutation_p(X, y, groups, acc))


def analyse(d: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows, m = block_features(d)
    db = m["levels_at_a12"]["db"]
    name = lambda k: "none" if k == 4 else NAMES[k]
    print(f"\n== {d.name}: carrier {m['carrier_hz'] / 1e3:.1f} kHz, {len(m['levels'])} blocks of {m['block_s']:g} s")
    print("   levels at A12 (same set-up, before the schedule): " +
          ", ".join(f"{NAMES[k]} {db[k]:+.1f} dB" for k in range(4)))
    table = {}
    print(f"   {'level':5s} {'blocks':>6s} " + " ".join(f"{f:>16s}" for f in FEATURES))
    for k in (0, 1, 2, 3, 4):
        sel = [r for r in rows if r["level"] == k]
        table[name(k)] = dict(blocks=len(sel), **{f: dict(mean=float(np.mean([r[f] for r in sel])) if sel else None,
                                                             sd=float(np.std([r[f] for r in sel])) if sel else None)
                                                    for f in FEATURES})
        if sel:
            print(f"   {name(k):5s} {len(sel):6d} " + " ".join(
                f"{np.mean([r[f] for r in sel]):9.3f}+-{np.std([r[f] for r in sel]):5.3f}" for f in FEATURES))
    pairs = {}
    print("   pairs (AUC / d'):")
    for hi, lo in ((0, 1), (1, 2), (0, 2), (2, 3), (0, 3), (0, 4), (3, 4)):
        A = [r for r in rows if r["level"] == hi]
        B = [r for r in rows if r["level"] == lo]
        if not A or not B:
            continue
        pairs[f"{name(hi)}-{name(lo)}"] = {f: dict(auc=auc([r[f] for r in A], [r[f] for r in B]),
                                                    dprime=dprime([r[f] for r in A], [r[f] for r in B])) for f in FEATURES}
        apart = f"{db[hi] - db[lo]:5.1f} dB apart" if lo < 4 else "carrier really off"
        print(f"     {name(hi):4s} vs {name(lo):4s} ({apart}): " + "  ".join(
            f"{f} {pairs[f'{name(hi)}-{name(lo)}'][f]['auc']:.2f} / {pairs[f'{name(hi)}-{name(lo)}'][f]['dprime']:+.1f}"
            for f in FEATURES))
    three = decide(rows, (0, 1, 2))
    onoff = decide(rows, (0, 3))
    onnone = decide(rows, (0, 4)) if any(r["level"] == 4 for r in rows) else None
    for what, r in (("max / mid / min (the ASK question)", three), ("max / zero (on / off keying on this board)", onoff),
                    ("max / none (carrier really off)", onnone)):
        if r:
            print(f"   decision {what}: {100 * r['accuracy']:.0f} % right of {r['blocks']} blocks "
                  f"(chance {100 * r['chance']:.0f} %), p = {r['p']:.4f}")
    span = db[0] - db[2]
    neigh = [(hi, lo) for hi, lo in ((0, 1), (1, 2)) if db[hi] - db[lo] >= NEIGHBOUR_DB]
    best = max([max(abs(pairs[f"{NAMES[hi]}-{NAMES[lo]}"][f]["auc"] - 0.5) + 0.5 for f in FEATURES) for hi, lo in neigh],
               default=float("nan"))
    if span < MIN_SPAN_DB:
        verdict = (f"NOT TESTED: max and min were only {span:.1f} dB apart at A12 in this set-up - no statement about "
                   "ASK levels (repeat on the body or in agar)")
    elif three["p"] < 0.05 or (best == best and best >= AUC_APART):
        verdict = (f"LEVELS TOLD APART: over {span:.1f} dB the Pad's map distinguishes the levels "
                   f"({100 * three['accuracy']:.0f} % of blocks, chance 33 %, p = {three['p']:.4f}; best neighbour AUC "
                   f"{best:.2f})")
    else:
        verdict = (f"LEVELS NOT TOLD APART: over {span:.1f} dB (max / mid / min = " +
                   " / ".join(f"{db[k]:+.1f}" for k in range(3)) + f" dB) the Pad's map reads the same - "
                   f"{100 * three['accuracy']:.0f} % of blocks right, chance 33 %, p = {three['p']:.2f}; best neighbour "
                   f"AUC {best:.2f}. On / off (max vs zero): {100 * onoff['accuracy']:.0f} % right, p = {onoff['p']:.4f}")
    print("   -> " + verdict)
    out = dict(run=d.name, carrier_hz=m["carrier_hz"], levels_at_a12_db=db, span_db=span, per_level=table, pairs=pairs,
               three_level=three, on_off=onoff, on_none=onnone, best_neighbour_auc=None if best != best else best,
               verdict=verdict, blocks=rows)
    (d / "level_test.json").write_text(json.dumps(out, indent=1))

    # ---- figure: every block as a dot, level means as a bar; x = the level as measured at A12
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.0), constrained_layout=True)
    order = [4, 3, 2, 1, 0]
    ticks = [f"none\n(off)", f"zero\n{db[3]:+.0f} dB", f"min\n{db[2]:+.1f} dB", f"mid\n{db[1]:+.1f} dB", f"max\n0 dB"]
    rng = np.random.default_rng(0)
    for ax, f in zip(axes, ("changed", "activity")):
        for x, k in enumerate(order):
            v = np.array([r[f] for r in rows if r["level"] == k])
            if not len(v):
                continue
            ax.scatter(x + rng.uniform(-0.16, 0.16, len(v)), v, s=14, color="#2a78d6", alpha=0.55, linewidths=0, zorder=3)
            ax.plot([x - 0.28, x + 0.28], [v.mean()] * 2, color="#1f1f1f", lw=1.6, zorder=4, solid_capstyle="butt")
        ax.set_xticks(range(len(order)), ticks, fontsize=8)
        ax.set_ylabel(FEATURE_LABEL[f], fontsize=9)
        ax.set_xlabel("Carrier level at the electrode (re max)", fontsize=9)
        ax.tick_params(axis="y", labelsize=8)
        ax.set_ylim(bottom=min(0, ax.get_ylim()[0]))
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.grid(axis="y", color="#d9d9d9", lw=0.5, zorder=0)
    fig.suptitle(f"OnePlus Pad, {m['carrier_hz'] / 1e3:.1f} kHz: map response per carrier level "
                 f"(dot = one {m['block_s']:g} s block, bar = mean)", fontsize=9)
    for ext in ("png", "pdf"):
        fig.savefig(d / f"level_test.{ext}", dpi=200)
    plt.close(fig)
    print(f"   {d / 'level_test.png'}")
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=("plan", "run", "analyse"))
    ap.add_argument("dir", nargs="?", help="analyse: the run folder")
    ap.add_argument("--carrier", type=float, default=184e3, help="carrier [Hz] (default 184 kHz -> 16 MHz / 87)")
    ap.add_argument("--block", type=float, default=2.0, help="block length [s] (default 2, at most 8)")
    ap.add_argument("--rounds", type=int, default=12, help="rounds of the four levels (default 12 = 48 blocks, 96 s)")
    ap.add_argument("--seed", type=int, default=1128, help="order of the levels")
    ap.add_argument("--lead", type=float, default=10.0, help="carrier-off recording before the schedule [s]")
    ap.add_argument("--tail", type=float, default=4.0, help="recording after the schedule [s]")
    ap.add_argument("--label", default="levels")
    ap.add_argument("--site", default="", help="e.g. belly2finger (recorded)")
    ap.add_argument("--current-ma", type=float, help="nominal current of the top level [mA] (2.5 = into 500 Ohm); "
                                                     "required for a person-connected run")
    ap.add_argument("--phantom", action="store_true", help="no person connected (agar): no current check")
    ap.add_argument("--note", default="")
    ap.add_argument("--port", help="serial port of the board (default: the Teensy relay)")
    ap.add_argument("--serial", help="adb serial of the OnePlus Pad (default: auto)")
    ap.add_argument("--adb", help="adb path")
    ap.add_argument("--yes", action="store_true", help="skip the Enter prompts")
    a = ap.parse_args()
    if not 0.8 <= a.block <= 8.0:
        raise SystemExit("--block 0.8 .. 8 s (the board's longest step is 8 s; under 0.8 s no frames are left)")
    if a.mode == "plan":
        import msp_tx as MTX
        n, f = MTX.carrier(a.carrier)
        show_plan(a, n, f)
        if a.current_ma is not None:
            PS.check_current([f], a.current_ma)
            print(f"  {a.current_ma:g} mA is within the IEC 60601-1 (type BF) limit at this carrier")
        return 0
    if a.mode == "analyse":
        if not a.dir:
            raise SystemExit("analyse: give the run folder")
        return analyse(Path(a.dir))
    return run(a)


if __name__ == "__main__":
    sys.exit(main())
