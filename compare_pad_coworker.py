"""Compare the coworker's OnePlus Pad through-body sweeps (analysis_em) with our pad_body_sweep.py run.

Both are scored on the coworker's metric (finger-ROI frame-to-frame diff RMS after subtracting the per-node
median template, stale frames dropped) and on map liveness (fraction of frames that changed), binned on our
carrier grid (+-5 % around each carrier = her 10 % / 1.66 s of sweep, ~11 frames, vs our 2 s ON windows).

usage: python3 -I compare_pad_coworker.py <analysis_em/cap_log> <our run dir> <our control dir> <out.png>
"""
import json, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

CAP, RUN, CTL, OUT = sys.argv[1:5]
HER = [("session_finger_log_100-10m_10Vpp_ungnd_10.4s", 10.4, "body #1"),
       ("session_finger_log_100-10m_10Vpp_ungnd_2_10.0s", 10.0, "body #2"),
       ("session_finger_log_100-10m_10Vpp_ungnd_nostylus_10.8s", 10.8, "body no-stylus")]
HER_CTL = "session_finger_log_control_2"

BLUE, ORANGE = "#2a78d6", "#eb6834"
INK, INK2, GRID, GREY = "#0b0b0b", "#52514e", "#e6e5e1", "#8a8985"


def her_cube(folder):
    path = f"{CAP}/{folder}/capacitance.csv"
    hdr = open(path).readline().strip().split(",")
    idx = [hdr.index(f"delta{i}") for i in range(38 * 54)]
    a = np.loadtxt(path, delimiter=",", skiprows=1, usecols=[hdr.index("elapsed_s")] + idx)
    return a[:, 1:].reshape(-1, 38, 54), a[:, 0]


def fingers(tmpl, n=4):
    pk = [(r, c, tmpl[r, c]) for r in range(1, 37) for c in range(1, 53)
          if tmpl[r, c] > 120 and tmpl[r, c] == tmpl[r - 1:r + 2, c - 1:c + 2].max()]
    pk.sort(key=lambda x: -x[2]); kept = []
    for p in pk:
        if all(abs(p[0] - k[0]) + abs(p[1] - k[1]) > 4 for k in kept):
            kept.append(p)
    return kept[:n]


def roi_ac(cube):
    """per frame-pair: median over fingers of ROI diff RMS; and live flag"""
    tmpl = np.median(cube, axis=0); fing = fingers(tmpl)
    d = np.diff(cube - tmpl, axis=0)
    ac = np.median([np.sqrt(np.mean(d[:, max(0, r - 2):r + 3, max(0, c - 2):c + 3] ** 2, axis=(1, 2)))
                    for r, c, _ in fing], axis=0)
    live = np.abs(np.diff(cube, axis=0)).sum(axis=(1, 2)) > 0
    return ac, live, fing


# ---- ours ----
meta = json.load(open(f"{RUN}/meta.json"))
fa = np.array(meta["carriers_hz_actual"]); blocks = meta["blocks"]
z = np.load(f"{RUN}/frames.npz"); F = z["F"].astype(float); t = z["t"] - meta["t_first"]
ac, live, fing_us = roi_ac(F); tc = t[1:]
our_on, our_lo, our_hi, our_live, our_off_live, our_n = [], [], [], [], [], []
off_ac = []
for b in blocks:
    on = (tc >= b["on"] + 0.35) & (tc < b["off"] - 0.1)
    off = (tc >= b["off"] + 0.35) & (tc < b["off"] + 1.9)
    x = ac[on & live]
    our_on.append(np.median(x) if x.size else np.nan)
    our_lo.append(np.min(x) if x.size else np.nan); our_hi.append(np.max(x) if x.size else np.nan)
    our_live.append(live[on].mean()); our_off_live.append(live[off].mean()); our_n.append(x.size)
    off_ac += list(ac[off & live])
our_on = np.array(our_on); our_n = np.array(our_n)
our_ok = np.where(our_n >= 3, our_on, np.nan)  # >= 3 updated frames in the ON window
# our control run (no TX, finger on)
zc = np.load(f"{CTL}/frames.npz"); acc, livec, _ = roi_ac(zc["F"].astype(float))
our_ctl_live = livec.mean()
our_ctl_ac = np.median(acc[livec]) if livec.any() else np.nan

# ---- hers ----
edges_lo, edges_hi = fa / 1.05, fa * 1.05
her = {}
for folder, t0, lab in HER:
    cube, te = her_cube(folder); a, lv, fg = roi_ac(cube)
    f = 100 * 10 ** ((te[1:] - t0) / 40.0); sel = (te[1:] >= t0) & (te[1:] <= t0 + 200)
    her[lab] = dict(f=f[sel], ac=a[sel], live=lv[sel], fing=fg)
cube, _ = her_cube(HER_CTL); a, lv, _ = roi_ac(cube)
her_ctl_med, her_ctl_95, her_ctl_live = np.median(a[lv]), np.percentile(a[lv], 95), lv.mean()

pool_f = np.concatenate([h["f"] for h in her.values()])
pool_ac = np.concatenate([h["ac"] for h in her.values()])
pool_lv = np.concatenate([h["live"] for h in her.values()])
her_bin, her_bin_live = [], []
for lo, hi in zip(edges_lo, edges_hi):
    m = (pool_f >= lo) & (pool_f < hi)
    x = pool_ac[m & pool_lv]
    her_bin.append(np.median(x) if x.size else np.nan)
    her_bin_live.append(pool_lv[m].mean() if m.any() else np.nan)
her_bin = np.array(her_bin); her_bin_live = np.array(her_bin_live)

# her full-resolution trace (pooled, live frames, rolling median over log-f)
grid = np.logspace(2, 7, 400)
her_line = np.array([np.median(pool_ac[(pool_f >= g / 1.03) & (pool_f < g * 1.03) & pool_lv])
                     if ((pool_f >= g / 1.03) & (pool_f < g * 1.03) & pool_lv).any() else np.nan for g in grid])
her_live_line = np.array([pool_lv[(pool_f >= g / 1.03) & (pool_f < g * 1.03)].mean()
                          if ((pool_f >= g / 1.03) & (pool_f < g * 1.03)).any() else np.nan for g in grid])

# ---- summary to stdout ----
print("our fingers", fing_us, "| her fingers", {k: [(r, c) for r, c, _ in v["fing"]] for k, v in her.items()})
print(f"her control ROI median {her_ctl_med:.2f} 95% {her_ctl_95:.2f} live {her_ctl_live:.2f}; "
      f"our OFF-live ROI median {np.median(off_ac):.2f}; our control live {our_ctl_live:.3f} ROI {our_ctl_ac:.2f}")
print(f"{'f':>8} {'her_ROI':>7} {'our_ROI':>7} {'her_live':>8} {'our_live':>8}")
for i, f in enumerate(fa):
    print(f"{f:8.0f} {her_bin[i]:7.1f} {our_on[i]:7.1f} {her_bin_live[i]:8.2f} {our_live[i]:8.2f}")
json.dump(dict(f=fa.tolist(), her_roi=her_bin.tolist(), our_roi=our_on.tolist(), her_live=her_bin_live.tolist(),
               our_live=our_live, our_off_live=our_off_live, her_ctl=[her_ctl_med, her_ctl_95, her_ctl_live],
               our_ctl_live=our_ctl_live), open(OUT.rsplit(".", 1)[0] + ".json", "w"), indent=1, default=float)

# ---- figure ----
plt.rcParams.update({"font.size": 10, "axes.edgecolor": GREY, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False})
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 9.2), sharex=True, gridspec_kw=dict(height_ratios=[1.35, 1]))
for ax in (ax1, ax2):
    ax.set_xscale("log"); ax.grid(True, which="major", color=GRID, lw=0.8); ax.set_axisbelow(True)
    ax.axvspan(fa[0] / 1.05, fa[-1] * 1.05, color="#f3f2ee", zorder=0)
    ax.axvline(7776, color=GREY, ls=":", lw=1)
ax1.text(7776 / 1.06, 2500, "7776 Hz\n(her 54 x 144)", color=INK2, fontsize=8.5, va="top", ha="right")
ax2.text(fa[0] * 1.02, 1.12, "frequencies in our sweep (1-490 kHz)", color=INK2, fontsize=8.5)

# panel 1: amplitude
ax1.axhspan(her_ctl_med, her_ctl_95, color=GREY, alpha=0.18, lw=0)
ax1.axhline(her_ctl_med, color=GREY, lw=1.2)
ax1.text(1.1e2 * 1.05, her_ctl_med * 0.72, f"her no-signal control {her_ctl_med:.1f} (95 % {her_ctl_95:.1f})",
         color=INK2, fontsize=8.5)
ax1.plot(grid, her_line, color=ORANGE, lw=1, alpha=0.45)
ax1.plot(fa, her_bin, color=ORANGE, lw=2, marker="o", ms=5, mec="white", mew=1, label="coworker: 10 Vpp floating, copper tape on wrist (3 sweeps, 4 fingers)")
ax1.vlines(fa, our_lo, our_hi, color=BLUE, lw=1, alpha=0.35)
ax1.plot(fa, our_ok, color=BLUE, lw=2, marker="o", ms=5, mec="white", mew=1, label="ours: TeensyTRX 0.1 mA galvanic, hand electrodes (1 sweep, 1 finger); bar = min-max")
thin = (our_n > 0) & (our_n < 3)
ax1.plot(fa[thin], our_on[thin], ls="none", marker="o", ms=5, mfc="white", mec=BLUE, mew=1.2, label="ours: only 1-2 updated frames in the window (not reliable)")
ax1.set_yscale("log"); ax1.set_ylim(0.8, 3000)
ax1.set_ylabel("finger-ROI frame-diff RMS (counts)\nmedian of updated frames")
ax1.set_title("OnePlus Pad through the body: coworker's sweep vs ours, scored the same way", loc="left",
              color=INK, fontsize=12.5, pad=24)
ax1.text(0, 1.02, "Same metric (her script): median-template residual, frame-to-frame RMS in a 5x5 ROI per finger, "
         "frozen frames dropped. Thin orange = her sweep at full resolution.", transform=ax1.transAxes,
         color=INK2, fontsize=8.5)
i_pk = np.nanargmax(her_bin)
ax1.annotate(f"her peak {her_bin[i_pk]:.0f} @ {fa[i_pk]/1e3:.1f} kHz", (fa[i_pk], her_bin[i_pk]),
             xytext=(fa[i_pk] * 2.2, her_bin[i_pk] * 1.6), color=INK2, fontsize=8.5,
             arrowprops=dict(arrowstyle="-", color=GREY, lw=0.8))
ax1.legend(loc="upper right", frameon=False, fontsize=8.5, bbox_to_anchor=(1, 1.0))

# panel 2: liveness
ax2.plot(grid, her_live_line, color=ORANGE, lw=1, alpha=0.45)
ax2.plot(fa, her_bin_live, color=ORANGE, lw=2, marker="o", ms=5, mec="white", mew=1, label="coworker: sweep (always on)")
ax2.plot(fa, our_live, color=BLUE, lw=2, marker="o", ms=5, mec="white", mew=1, label="ours: carrier ON windows")
ax2.plot(fa, our_off_live, color=BLUE, lw=1.2, ls="--", alpha=0.6, label="ours: OFF windows")
ax2.axhline(her_ctl_live, color=GREY, lw=1.2)
ax2.axhline(our_ctl_live, color=GREY, lw=1.2, ls="--")
ax2.text(1.1e2 * 1.05, her_ctl_live - 0.07, f"her control (no signal): {her_ctl_live:.2f}", color=INK2, fontsize=8.5)
ax2.text(1.1e2 * 1.05, our_ctl_live + 0.03, f"our control (no TX): {our_ctl_live:.3f}", color=INK2, fontsize=8.5)
ax2.set_ylim(-0.03, 1.22); ax2.set_yticks([0, 0.25, 0.5, 0.75, 1])
ax2.set_ylabel("fraction of frames\nin which the map changed")
ax2.set_xlim(100, 1e7); ax2.set_xlabel("carrier frequency (Hz)  -  hers: +-15 % (sweep start time estimated)")
ax2.legend(loc="center left", frameon=False, fontsize=8.5, ncol=1, bbox_to_anchor=(0.035, 0.5))
fig.tight_layout(); fig.savefig(OUT, dpi=140); fig.savefig(OUT.rsplit(".", 1)[0] + ".pdf")
print("wrote", OUT)
