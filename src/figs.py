"""Figures and tables of the paper, all read from results/*.csv and rtm_images.npz."""
import sys, os; os.chdir(os.path.dirname(os.path.abspath(__file__)) + "/.."); from util import *
def rows(f, k): return [l.strip().split(",") for l in open("results/" + f) if l.startswith(k + ",")]
def perf(f, fmt, grid, pick): return max((float(r[5]), r[2], float(r[6]), float(r[7])) for r in rows(f, "perf") if r[1].startswith(fmt) and r[3] == grid and pick(r[2]))
E = {(r[1][:3], r[2].split("-")[0]): [float(x) for x in r[4:]] for r in rows("L4_final.csv", "err")}; N = [720 * i for i in range(1, 6)]
# 1. rounding error: growth in time, and law in T, with the control
f, a = plt.subplots(1, 2, figsize=(7.2, 2.7)); L = [("two4", "two levels, $T=1$", C["red"]), ("inc", "increment, $T=1$", C["orange"]), ("b2", "increment, $T=2$", C["teal"]), ("b3", "increment, $T=3$", C["green"]), ("b4", "increment, $T=4$", C["blue"])]
for k, l, c in L: a[0].loglog(N, E["f16", k], "o-", color=c, label=l)
a[0].loglog(N, E["f32", "two4"], "s--", color=C["grey"], label="32 bits"); a[0].set(xlabel="time step", ylabel="relative error to 64 bits", ylim=(1.5e-6, .12)); a[0].set_xticks(N, map(str, N)); a[0].minorticks_off(); a[0].legend(fontsize=6, ncol=2, loc="lower right")
T = np.array([1, 2, 3, 4]); e = np.array([E["f16", k][-1] for k in ("inc", "b2", "b3", "b4")]); x = np.linspace(1, 4.2, 50)
a[1].plot(x, 100 * e[0] / np.sqrt(x), "-", color=C["grey"], label="$\\varepsilon_1/\\sqrt{T}$, no fit"); a[1].plot(T, 100 * e, "o", color=C["blue"], ms=7, label="cache in 32 bits"); a[1].plot([3], [100 * E["f16", "f3"][-1]], "X", color=C["red"], ms=8, label="control: cache in 16 bits")
a[1].set(xlabel="steps per memory trip $T$", ylabel="error after 3600 steps (%)", ylim=(0, 1.15), xticks=T); a[1].legend(fontsize=7, loc="lower left"); f.tight_layout(); save(f, "figures/error.pdf"); print("sqrt check", e[0] / e, np.sqrt(T))
# 2. speed on three cards
G = [("T4", "T4_v2_vector.csv", "384x384x384", "T4_v3_ceiling.csv", ["128x64x16", "128x64x32"]), ("L4", "L4_final.csv", "512x512x512", "L4_v5_sizes.csv", ["128x128x128"]), ("A100", "A100.csv", "512x512x512", "A100.csv", ["128x128x128"])]
tab, pts = [], []; f, a = plt.subplots(1, 2, figsize=(7.2, 2.7)); w = .2
for i, (g, fl, grid, fc, cg) in enumerate(G):
    for j, fmt in enumerate(("f32", "f16")):
        base = perf(fl, fmt, grid, lambda v: v.startswith("two4")); blk = perf(fl, fmt, grid, lambda v: v[0] == "b"); ceil = max(perf(fc, fmt, q, lambda v: v.startswith("two4")) for q in cg); fast = perf(fl, fmt, grid, lambda v: v[0] == "f") if fmt == "f16" else None
        for m, (b, al) in enumerate(((base, .45), (blk, 1))): p = i + (2 * j + m - 1.5) * w; a[0].bar(p, b[0], w * .92, color=C["orange" if j == 0 else "blue"], alpha=al, yerr=[[b[0] - b[2]], [b[3] - b[0]]], error_kw=dict(lw=.7)); a[0].text(p, b[0] * 1.06, f"{b[0]:.0f}", ha="center", fontsize=6.5)
        pts.append((g, fmt, ceil[0] / base[0], blk[0] / base[0])); tab.append([g, "32" if j == 0 else "16", f"{base[0]:.1f}", f"{blk[0]:.1f}", blk[1][1], f"{fast[0]:.1f}" if fast else "--", f"{ceil[0]:.0f}", f"{ceil[0]/base[0]:.2f}", f"{blk[0]/base[0]:.2f}"])
a[0].set_yscale("log"); a[0].set_ylim(5, 190); a[0].set_yticks([5, 10, 20, 50, 100], ["5", "10", "20", "50", "100"]); a[0].minorticks_off(); a[0].set_xticks(range(3), [g[0] for g in G]); a[0].set_ylabel("billion points per second")
from matplotlib.patches import Patch
a[0].legend(handles=[Patch(color=C["orange"], alpha=.45, label="32 bits, $T=1$"), Patch(color=C["orange"], label="32 bits, best $T>1$"), Patch(color=C["blue"], alpha=.45, label="16 bits, $T=1$"), Patch(color=C["blue"], label="16 bits, best $T>1$")], fontsize=6, loc="upper left")
for g, fm, x, y in pts: a[1].plot(x, y, "o" if fm == "f32" else "s", color=C["orange" if fm == "f32" else "blue"], ms=7); a[1].annotate(f"{g}, {fm[1:]} bits", (x, y), xytext=(-4, 7) if x < .9 else (6, -3) if x < 2.5 else (-8, 6), textcoords="offset points", fontsize=7, ha="left" if x < 2.5 else "right")
a[1].axhline(1, color="k", lw=.8, ls=":"); a[1].set(xlabel="headroom $H$ = speed in cache / speed from DRAM", ylabel="gain of blocking", xlim=(.7, 3.7), ylim=(.4, 1.85)); f.tight_layout(); save(f, "figures/speed.pdf")
table("results/speed.tex", ["GPU", "bits", "$T=1$", "best $T>1$", "$T$", "16-bit cache", "in cache", "$H$", "gain"], tab); print(tab)
# 3. physics
A = {(r[1], r[2].split("-")[0]): [float(x) for x in r[4:]] for r in rows("L4_strong.csv", "ana")}; R = {(r[1], r[2].split("-")[0]): r[5:] for r in rows("L4_strong.csv", "rtm")}
nm = [("f64", "inc", "64 bits"), ("f32", "two4", "32 bits, $T=1$"), ("f16", "two4", "16 bits, two levels, $T=1$"), ("f16", "c0", "16 bits, increment, $T=1$"), ("f16", "c3", "16 bits, compensated, $T=1$"), ("f16", "b2", "16 bits, increment, $T=2$"), ("f16", "b4", "16 bits, increment, $T=4$"), ("f16", "r4", "16 bits, compensated, $T=4$")]
table("results/physics.tex", ["Storage", "step 200", "step 400", "step 600", "image error", "image correlation"], [[l] + [f"{100*v:.2f}\\,\\%" for v in A[k, v_]] + ([f"{100*float(R[k,v_][0]):.2g}\\,\\%" if float(R[k, v_][0]) > 1e-4 else "0.002\\,\\%", R[k, v_][1]] if (k, v_) in R else ["reference", "1"]) for k, v_, l in nm])
d = np.load("results/rtm_images.npz"); f, a = plt.subplots(1, 3, figsize=(7.2, 2.5), sharey=True)
for ax, k, t in zip(a, ("f64", "f16two4_16_8_4", "f16b4_32_0_16_8_4"), ("image, 64 bits", "16 bits, two levels: error $\\times 50$", "16 bits, $T=4$: error $\\times 50$")): m = ax.imshow(d[k], cmap="RdBu_r", vmin=-127, vmax=127, extent=(0, 1.92, 1.92, 0)); ax.set_title(t, fontsize=8); ax.set_xlabel("x (km)"); ax.grid(False)
n = 192; X = np.arange(n); q = (X - n / 2) / (n / 5)
for ax in a[:1]: ax.plot(X * .01, .01 * n * (.42 - .10 * np.exp(-q * q)), "k--", lw=.8); ax.plot(X * .01, .01 * n * np.where(X > n * .65, .62, .56), "k--", lw=.8)
a[0].set_ylabel("depth (km)"); f.tight_layout(); save(f, "figures/rtm.pdf")
# 4. against compensated sums and Deepwave
S = {(r[1][:3], r[2].split("-")[0]): float(r[-1]) for r in rows("L4_strong.csv", "err")}; P, Q = ({(r[1][:3], r[2].split("-")[0]): float(r[5]) for r in rows("L4_layer.csv", k)} for k in ("perf", "layer")); D = {(r[2], r[3]): float(r[4]) for r in rows("L4_strong.csv", "deepwave")}
f, a = plt.subplots(figsize=(4.9, 2.9)); fam = [("one step, two levels", ["two4"], "v", "red"), ("one step, compensated ($p$; $p$ and $d$)", ["c1", "c3"], "D", "orange"), ("blocked, $T=2,3,4$", ["b2", "b3", "b4"], "o", "blue"), ("blocked and compensated, $T=2,3,4$", ["r2", "r3", "r4"], "s", "green")]
for l, k, m, c in fam:
    x, y = [P["f16", i] for i in k], [100 * S["f16", i] for i in k]; a.plot(x, y, m, color=C[c], ms=7, label=l)
    for i, u, v in zip(k, x, y):
        if i[0] in "br": a.annotate(i[1], (u, v), xytext=(6, -3), textcoords="offset points", fontsize=7)
a.set(xlabel="billion points per second (L4, $512^3$)", ylabel="error after 3600 steps (%)", yscale="log", xlim=(9, 41), ylim=(.2, 7)); a.set_yticks([.25, .5, 1, 2], ["0.25", "0.5", "1", "2"]); a.minorticks_off(); a.legend(fontsize=6.5, loc="upper left"); save(f, "figures/tradeoff.pdf")
R4 = [("32 bits, $T=1$", "f32", "two4", 12), ("32 bits, blocked, $T=4$", "f32", "b4", 12), ("16 bits, two levels, $T=1$", "f16", "two4", 6), ("16 bits, compensated ($p$ and $d$), $T=1$", "f16", "c3", 12), ("16 bits, blocked, $T=2$", "f16", "b2", 6), ("16 bits, blocked, $T=4$", "f16", "b4", 6), ("16 bits, blocked and compensated, $T=4$", "f16", "r4", 8)]
table("results/strong.tex", ["Version", "bytes/point", "no layer", "with layer", "error"], [["Deepwave 0.1.1, 32 bits", "--", f"{D['pml0','512']:.1f}", f"{D['pml20','512']:.1f}$^*$", "--"]] + [[l, b, f"{P[k, v]:.1f}", f"{Q[k, v]:.1f}", f"{100*S[k, v]:.2g}\\,\\%"] for l, k, v, b in R4])
c = [S["f16", "c1"] / S["f16", i] for i in ("r2", "r3", "r4")]; z = {r[2].split("-")[0]: float(r[-1]) for r in rows("L4_strong.csv", "serr") if r[1][:3] == "f16"}; print("law, compensated", c, "law, layer", [z["c0"] / z[i] for i in ("b2", "b3", "b4")], [z["c1"] / z[i] for i in ("r2", "r3", "r4")])
print("r4/c3 speed, error", P["f16", "r4"] / P["f16", "c3"], S["f16", "c3"] / S["f16", "r4"], "layer gains", Q["f16", "b2"] / Q["f16", "two4"], Q["f32", "b4"] / Q["f32", "two4"])
