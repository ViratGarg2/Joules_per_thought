"""Figures for the Joules per Thought blog (README.md).

Numbers are copied from the result tables named next to each figure (results/tables/*.md); the accuracy-vs-energy
curve (fig 5) is recomputed from the recorded probes with analysis/stop_rules_probes.py.

Usage: copy this file to blog/ in a checkout of
https://github.com/Nidhishj/Energy-Benchmarking-for-Reasoning-Models-PAA-Project and run  python blog/make_figures.py
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "blog" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
GRAY, INK, INK2, GRID = "#b4b4b4", "#191919", "#666666", "#e6e6e6"
CTX = [256, 512, 1024, 2048, 4096, 8192, 16384, 32768]
LAB = ["256", "512", "1k", "2k", "4k", "8k", "16k", "32k"]

plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "font.family": "DejaVu Sans"})


def style(ax, xlabel, ylabel):
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=180, facecolor="white")
    plt.close(fig)
    print("wrote", OUT / name)


# ---------------------------------------------------------------- 1. where one token's energy goes
# results/tables/A_decode_pro5000.md (Qwen3-8B, RTX PRO 5000, replay, default cache)
full = [4.89, 4.95, 5.04, 5.25, 5.61, 6.30, 7.74, 10.87]
attn_sh = [.25, .26, .27, .28, .31, .37, .54, .67]
mlp_sh = [.57, .57, .56, .54, .50, .45, .36, .26]
attn = [f * a for f, a in zip(full, attn_sh)]
mlp = [f * m for f, m in zip(full, mlp_sh)]
rest = [f - a - m for f, a, m in zip(full, attn, mlp)]
fig, ax = plt.subplots(figsize=(7.2, 4.2))
x = range(len(CTX))
kw = dict(width=0.62, edgecolor="white", linewidth=2)
ax.bar(x, mlp, color=AQUA, label="MLP (all 36 layers)", **kw)
ax.bar(x, attn, bottom=mlp, color=BLUE, label="Attention (all 36 layers)", **kw)
ax.bar(x, rest, bottom=[m + a for m, a in zip(mlp, attn)], color=GRAY, label="Norms, LM head, glue", **kw)
for i in (0, 7):
    ax.text(i, mlp[i] / 2, f"{mlp_sh[i]:.0%}", ha="center", va="center", color="white", fontsize=9, weight="bold")
    ax.text(i, mlp[i] + attn[i] / 2, f"{attn_sh[i]:.0%}", ha="center", va="center", color="white", fontsize=9,
            weight="bold")
for i in x:
    ax.text(i, full[i] + 0.15, f"{full[i]:.1f}", ha="center", va="bottom", color=INK, fontsize=8.5)
ax.set_xticks(list(x), LAB)
ax.set_ylim(0, 12)
style(ax, "Context length L (tokens already in the answer)", "Energy per new token (J)")
ax.legend(frameon=False, loc="upper left", fontsize=9)
ax.set_title("Qwen3-8B, one decode step, RTX PRO 5000: attention 25% → 67%, MLP flat", fontsize=10, color=INK,
             loc="left")
save(fig, "fig1_component_energy.png")

# ---------------------------------------------------------------- 2. replay vs live decoding
# results/tables/P3_kv_cache_pro5000.md, section 2 (I-11, RTX PRO 5000)
c6 = [256, 1024, 4096, 8192, 16384, 32768]
l6 = ["256", "1k", "4k", "8k", "16k", "32k"]
live_d = [4.86, 4.86, 5.21, 5.56, 6.38, 8.37]
rep_d = [4.88, 5.05, 5.63, 6.31, 7.76, 10.91]
live_i = [4.81, 4.80, 5.04, 5.21, 5.51, 6.09]
rep_i = [4.88, 4.92, 5.03, 5.19, 5.49, 6.13]
fig, axs = plt.subplots(1, 2, figsize=(8.6, 3.8), sharey=True)
for ax, live, rep, title in ((axs[0], live_d, rep_d, "Default Hugging Face cache (copies the cache every token)"),
                             (axs[1], live_i, rep_i, "In-place cache (no copy)")):
    xi = range(len(c6))
    ax.plot(xi, live, color=BLUE, lw=2, marker="o", ms=6, mec="white", mew=1.5, label="Live decoding (ground truth)")
    ax.plot(xi, rep, color=ORANGE, lw=2, ls="--", marker="s", ms=6, mec="white", mew=1.5, label="Replay (CLEAR-style)")
    ax.set_xticks(list(xi), l6)
    style(ax, "Context length L", "")
    ax.set_title(title, fontsize=9, color=INK, loc="left")
    ax.text(0.0, 9.4 if rep[-1] > live[-1] + 1 else 7.0, f"at 32k: replay / live = {rep[-1] / live[-1]:.0%}",
            fontsize=9, color=INK)
axs[0].set_ylabel("Energy per token (J)")
axs[0].text(5.1, live_d[-1], "live", color=INK2, fontsize=8.5, va="center")
axs[0].text(5.1, rep_d[-1], "replay", color=INK2, fontsize=8.5, va="center")
axs[0].legend(frameon=False, loc="upper left", fontsize=8.5)
axs[0].set_ylim(4, 11.8)
save(fig, "fig2_replay_vs_live.png")

# ---------------------------------------------------------------- 3. architecture: growth of per-token cost
# Qwen3: live decoding, P3_kv_cache_pro5000.md section 2 (default and in place), RTX PRO 5000.
# Nemotron: Nemotron_attn_ada.md section 2 (NVIDIA's code vs in place + GQA), RTX 6000 Ada.
series = [
    ("Qwen3-8B, default cache", live_d, BLUE, "-"),
    ("Qwen3-8B, in-place cache", live_i, BLUE, "--"),
    ("Nemotron-Nano-9B-v2, NVIDIA's code", [6.83, 7.14, 7.37, 7.67, 8.61, 9.82], ORANGE, "-"),
    ("Nemotron-Nano-9B-v2, our attention fix", [6.88, 6.90, 7.02, 7.06, 7.23, 7.28], ORANGE, "--"),
]
fig, ax = plt.subplots(figsize=(7.4, 4.2))
xi = list(range(len(c6)))
for name, v, col, ls in series:
    idx = [100 * y / v[0] for y in v]
    ax.plot(xi, idx, color=col, ls=ls, lw=2, marker="o", ms=5, mec="white", mew=1.2, label=name)
    ax.text(5.12, idx[-1], f"+{idx[-1] - 100:.0f}%", color=INK, fontsize=9, va="center")
ax.set_xticks(xi, l6)
ax.set_xlim(-0.2, 5.6)
style(ax, "Context length L", "Energy per token (index, L = 256 → 100)")
ax.legend(frameon=False, loc="upper left", fontsize=8.5)
ax.set_title("Per-token cost growth from 256 to 32k tokens: set by attention layers and software",
             fontsize=10, color=INK, loc="left")
save(fig, "fig3_architecture_growth.png")

# ---------------------------------------------------------------- 4. optimizations: one 32k-token answer
# results/tables/Graphs_ada0.md (RTX 6000 Ada, same GPU and queue for all arms)
rows = [("Qwen3-8B", "Hugging Face default", 311), ("Qwen3-8B", "+ in-place KV cache", 247),
        ("Qwen3-8B", "+ CUDA graphs (default cache)", 245), ("Qwen3-8B", "in-place cache + CUDA graphs", 189),
        ("Nemotron", "attention fix (in-place KV + GQA)", 262), ("Nemotron", "+ no host syncs", 194),
        ("Nemotron", "+ CUDA graphs", 169)]
fig, ax = plt.subplots(figsize=(7.6, 3.9))
ys = [0, 1, 2, 3, 4.8, 5.8, 6.8]
base = {"Qwen3-8B": 311, "Nemotron": 262}
for y, (m, lab, v) in zip(ys, rows):
    col = BLUE if m == "Qwen3-8B" else ORANGE
    ax.barh(y, v, color=col, height=0.62, edgecolor="white", linewidth=2)
    d = v / base[m] - 1
    ax.text(v + 4, y, f"{v} kJ" + (f"  ({d:+.0%})" if d else ""), va="center", fontsize=9, color=INK)
ax.set_yticks(ys, [f"{lab}" for _, lab, _ in rows], fontsize=9)
ax.invert_yaxis()
ax.set_xlim(0, 370)
ax.text(-0.01, -0.9, "Qwen3-8B", transform=ax.get_yaxis_transform(), ha="right", fontsize=9.5, weight="bold",
        color=INK)
ax.text(-0.01, 3.9, "Nemotron-Nano-9B-v2", transform=ax.get_yaxis_transform(), ha="right", fontsize=9.5,
        weight="bold", color=INK)
style(ax, "Energy to decode one 32,768-token answer (kJ, RTX 6000 Ada)", "")
ax.grid(axis="y", visible=False)
ax.grid(axis="x", color=GRID, lw=0.8)
save(fig, "fig4_optimizations.png")

# ---------------------------------------------------------------- 5. accuracy vs energy on AIME
sys.path.insert(0, str(ROOT))
import os  # noqa: E402

os.chdir(ROOT)
from analysis import stop_rules_probes as S  # noqa: E402

pro = S.fit_cost("PRO 5000", S.LIVE["PRO 5000"])
S._PRO.append(pro)
tr = S.load_traces(str(S.RESULTS.parent / S.PROBES))
fullt = S.full_thinking(tr, pro)
caps = []
for T in range(2 * S.EVERY, 32 * S.EVERY, S.EVERY):
    d = S.evaluate(tr, S.pol_cap(T), pro, probes_used=False)
    caps.append((T, d.J.mean() / 1e3, 100 * d.correct.mean()))
ceil = S.evaluate(tr, S.pol_oracle(giveup=True), pro)
cap16 = next((kj, acc) for T, kj, acc in caps if T == 16 * 1024)
agree = S.evaluate(tr, S.pol_agree(), pro)

fig, ax = plt.subplots(figsize=(7.4, 4.5))
ax.plot([c[1] for c in caps], [c[2] for c in caps], color=INK2, lw=2, label="Fixed thinking cap, 2k → 31k tokens")
for T, kj, acc in caps:
    if T // 1024 in (2, 4, 8):
        ax.scatter(kj, acc, color=INK2, s=28, zorder=4)
        ax.annotate(f"{T // 1024}k cap", (kj, acc), textcoords="offset points", xytext=(6, -12), fontsize=8.5,
                    color=INK)
pts = [  # E2_stop_rules.md (leave-one-problem-out) and the recomputed points above
    ("Full thinking", fullt.J.mean() / 1e3, 100 * fullt.correct.mean(), INK, "s", (-34, 9)),
    ("16k cap", cap16[0], cap16[1], INK2, "o", None),
    ("Best confidence rule (R6, ours)", 78.7, 66.0, BLUE, "D", None),
    ("Hidden-state probe (trained)", 85.9, 66.0, AQUA, "P", None),
    ("Answers agree twice (Dynasor-style)", agree.J.mean() / 1e3, 100 * agree.correct.mean(), ORANGE, "^", (8, -3)),
    ("Ceiling: stop at first correct answer, else give up", ceil.J.mean() / 1e3, 100 * ceil.correct.mean(), INK,
     "*", (8, 4)),
]
for lab, kj, acc, col, m, off in pts:
    ax.scatter(kj, acc, color=col, marker=m, s=150 if m == "*" else 70, zorder=5, edgecolor="white", linewidth=1.5)
    if off is not None:
        ax.annotate(lab, (kj, acc), textcoords="offset points", xytext=off, fontsize=8.5, color=INK)
arrow = dict(arrowstyle="-", color=INK2, lw=0.8)
call = {"16k cap": (61, 60, f"16k cap: {cap16[1]:.0f}%, {100 * (1 - cap16[0] / (fullt.J.mean() / 1e3)):.0f}% saved"),
        "Best confidence rule (R6, ours)": (58, 45, "Best confidence rule (R6, ours): 66%, 18% saved"),
        "Hidden-state probe (trained)": (66, 52.5, "Hidden-state probe (trained): 66%, 11% saved")}
for lab, kj, acc, col, m, off in pts:
    if lab in call:
        tx, ty, text = call[lab]
        ax.annotate(text, (kj, acc), xytext=(tx, ty), fontsize=8.5, color=INK, arrowprops=arrow)
style(ax, "Energy per answer (kJ, priced with measured RTX PRO 5000 cost per token)", "Accuracy (%)")
ax.set_ylim(10, 80)
ax.set_xlim(0, 105)
ax.legend(frameon=False, loc="lower right", fontsize=8.5)
ax.set_title("AIME 2024+25, Qwen3-8B, 120 thinking answers: a plain cap beats adaptive stopping",
             fontsize=10, color=INK, loc="left")
save(fig, "fig5_accuracy_vs_energy.png")


# ---------------------------------------------------------------- 6. thinking on vs off: energy follows tokens
# results/runs/B2b_aime (one card: RTX 6000 Ada, GPU 1 copy, 60 problems, thinking on and off)
import json  # noqa: E402

import numpy as np  # noqa: E402

AIME_RUN = ROOT / "results/runs/B2b_aime/20261117-000045_B2b_aime_gpu1_725358c0/measurements.jsonl"
rows = [json.loads(line) for line in open(AIME_RUN)]
fig, axs = plt.subplots(1, 2, figsize=(9.6, 4.0))
ax = axs[0]
for mode, col, mk, lab in (("off", ORANGE, "o", "Thinking off"), ("on", BLUE, "o", "Thinking on")):
    r = [x for x in rows if x["mode"] == mode]
    ax.scatter([x["output_len"] / 1e3 for x in r], [(x["E_end_mJ"] - x["E_start_mJ"]) / 1e6 for x in r], s=26,
               color=col, edgecolor="white", linewidth=0.8, label=lab, zorder=3)
first = []  # measured J/token of each answer's first 1,024 tokens (prompt prefill included)
for x in rows:
    c = next(c for c in x["checkpoints"] if c["k"] == 1024) if x["output_len"] >= 1024 else None
    if c:
        first.append(c["E_mJ"] / 1024 / 1e3)
a = float(np.median(first))
T = np.linspace(0, 32768, 200)
ax.plot(T / 1e3, a * T / 1e3, color=INK2, ls=":", lw=1.5,
        label=f"If every token cost as much as the first 1k ({a:.1f} J)")
style(ax, "Tokens generated per answer (thousands)", "Energy per answer (kJ)")
ax.legend(frameon=False, fontsize=8, loc="upper left")
ax.set_title("(a) Energy per answer ≈ number of tokens", fontsize=9.5, color=INK, loc="left")

ax = axs[1]
by_pos = {}
for x in rows:
    ck = [c for c in x["checkpoints"] if c["k"] >= 1024]
    for c0, c1 in zip(ck, ck[1:]):
        by_pos.setdefault(c0["k"], []).append((c1["E_mJ"] - c0["E_mJ"]) / (c1["k"] - c0["k"]) / 1e3)
pos = sorted(p for p, v in by_pos.items() if len(v) >= 8)
med = [np.median(by_pos[p]) for p in pos]
lo = [np.percentile(by_pos[p], 25) for p in pos]
hi = [np.percentile(by_pos[p], 75) for p in pos]
ax.fill_between([p / 1e3 for p in pos], lo, hi, color=BLUE, alpha=0.18, lw=0, label="middle 50% of answers")
ax.plot([p / 1e3 for p in pos], med, color=BLUE, lw=2, label="median")
ax.annotate(f"{med[0]:.1f} J", (pos[0] / 1e3, med[0]), textcoords="offset points", xytext=(6, -4), fontsize=8.5,
            color=INK)
ax.annotate(f"{med[-1]:.1f} J", (pos[-1] / 1e3, med[-1]), textcoords="offset points", xytext=(-30, 8), fontsize=8.5,
            color=INK)
style(ax, "Position in the answer (thousands of tokens)", "Energy per token (J)")
ax.legend(frameon=False, fontsize=8, loc="upper left")
ax.set_title("(b) …but each later token costs a bit more", fontsize=9.5, color=INK, loc="left")
save(fig, "fig0_tokens_vs_energy.png")

# ---------------------------------------------------------------- 7. Exp B: correct vs wrong
# (a) results/tables/P3_expb_pairs_pro5000.md section 2 (full step, mJ; mean ± std over traces), RTX PRO 5000
Ls = ["1k", "4k", "8k", "16k"]
cls = {"Correct (5)": ([5034.0, 5621.4, 6347.3, 7746.8], [17.8, 20.9, 31.1, 7.9], BLUE, -0.18),
       "Wrong (5)": ([5032.1, 5622.3, 6331.0, 7750.7], [10.8, 13.5, 37.6, 19.4], ORANGE, 0.0),
       "Thinking off (2)": ([5030.5, 5605.7, 6369.4, None], [7.7, 10.4, 49.5, None], AQUA, 0.18)}
fig, axs = plt.subplots(1, 2, figsize=(9.6, 3.9))
ax = axs[0]
for lab, (m, s, col, dx) in cls.items():
    xs = [i + dx for i, v in enumerate(m) if v is not None]
    ax.errorbar(xs, [v / 1e3 for v in m if v is not None], yerr=[v / 1e3 for v in s if v is not None], fmt="o",
                color=col, ms=7, mec="white", mew=1.2, capsize=3, label=lab)
ax.set_xticks(range(4), Ls)
style(ax, "Context length L", "Energy of one decode step (J)")
ax.legend(frameon=False, fontsize=8, loc="upper left")
ax.set_title("(a) Same context → same cost (difference ≤ 0.3%)", fontsize=9.5, color=INK, loc="left")
# (b) thinking length of correct vs wrong answers, both AIME copies, thinking on
ax = axs[1]
allrows = []
for f in (ROOT / "results/runs/B2b_aime").glob("*/measurements.jsonl"):
    allrows += [json.loads(line) for line in open(f)]
on = [x for x in allrows if x["mode"] == "on"]
bins = np.arange(0, 33, 2)
for ok, col, lab in ((True, BLUE, "Correct"), (False, ORANGE, "Wrong")):
    ax.hist([x["output_len"] / 1e3 for x in on if x["correct"] == ok], bins=bins, color=col, alpha=0.75,
            edgecolor="white", linewidth=1.5, label=f"{lab} ({sum(x['correct'] == ok for x in on)})")
E = lambda xs: sum(x["E_end_mJ"] - x["E_start_mJ"] for x in xs)  # noqa: E731
wrong = [x for x in on if not x["correct"]]
ax.text(0.98, 0.97, f"Wrong answers: {len(wrong) / len(on):.0%} of answers,\n{E(wrong) / E(on):.0%} of the energy",
        transform=ax.transAxes, ha="right", va="top", fontsize=8.5, color=INK)
style(ax, "Tokens per answer (thousands)", "Answers")
ax.legend(frameon=False, fontsize=8, loc="center right")
ax.set_title("(b) Wrong answers are long", fontsize=9.5, color=INK, loc="left")
save(fig, "fig6_correct_vs_wrong.png")

# ---------------------------------------------------------------- 8. Exp C: cutting thinking short
# (a) results/tables/C_pro5000.md (MATH, 54 traces, RTX PRO 5000); (b) results/tables/Caps_aime.md (copy 1 energy,
# accuracy over both copies, RTX 6000 Ada)
fig, axs = plt.subplots(1, 2, figsize=(9.6, 4.0))
math_pts = [("off", 2.483, 98.1), ("25%", 6.056, 98.1), ("50%", 9.698, 100), ("75%", 13.284, 100),
            ("full", 17.088, 100)]
aime_pts = [("off", 19.1, 25), ("2k", 29.1, 28), ("4k", 39.5, 41), ("8k", 62.2, 56), ("16k", 90.7, 68),
            ("full", 117.0, 68)]
for ax, pts, title, xl, yl in ((axs[0], math_pts, "(a) MATH: keep 25% of the thinking, lose almost nothing",
                                "Energy per answer (kJ, RTX PRO 5000)", (90, 102)),
                               (axs[1], aime_pts, "(b) AIME: caps hurt below 16k tokens",
                                "Energy per answer (kJ, RTX 6000 Ada)", (15, 75))):
    ax.plot([p[1] for p in pts[1:]], [p[2] for p in pts[1:]], color=BLUE, lw=2, marker="o", ms=7, mec="white",
            mew=1.2, zorder=3, label="Thinking kept / capped")
    ax.scatter(pts[0][1], pts[0][2], color=ORANGE, s=60, zorder=4, edgecolor="white", linewidth=1.2,
               label="Thinking off")
    for lab, kj, acc in pts:
        ax.annotate(lab, (kj, acc), textcoords="offset points", xytext=(4, 7), fontsize=8.5, color=INK)
    ax.set_ylim(*yl)
    style(ax, xl, "Accuracy (%)")
    ax.set_title(title, fontsize=9.5, color=INK, loc="left")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
save(fig, "fig7_cut_thinking.png")


# ---------------------------------------------------------------- 9. a JEV-style decision model: Laya
# results/tables/Laya_english.md, "ours" run (RTX 6000 Ada, BF16, batch 1, 3-option question). Whole-model parts =
# 10 global layers (layer 6) + 18 sliding-window layers (layer 5).
toks = ["64", "128", "256", "512"]
L5a, L6a = [24.845, 27.878, 29.909, 38.643], [26.403, 27.517, 29.484, 38.644]
L5m, L6m = [6.248, 11.681, 15.317, 19.242], [6.344, 11.337, 15.359, 18.902]
head = [82.693, 86.597, 98.413, 132.312]
fullm = [1339.917, 1463.177, 1732.006, 2318.156]
watts = [86, 94, 107, 143]
att = [(10 * b + 18 * a) / 1e3 for a, b in zip(L5a, L6a)]
mlp9 = [(10 * b + 18 * a) / 1e3 for a, b in zip(L5m, L6m)]
hd = [h / 1e3 for h in head]
oth = [f / 1e3 - a - m - h for f, a, m, h in zip(fullm, att, mlp9, hd)]
fig, axs = plt.subplots(1, 2, figsize=(9.6, 4.0))
ax = axs[0]
xi = range(4)
kw = dict(width=0.6, edgecolor="white", linewidth=2)
ax.bar(xi, mlp9, color=AQUA, label="MLP (28 layers)", **kw)
ax.bar(xi, att, bottom=mlp9, color=BLUE, label="Attention (28 layers)", **kw)
b2_ = [m + a for m, a in zip(mlp9, att)]
ax.bar(xi, hd, bottom=b2_, color=ORANGE, label="Decision head", **kw)
ax.bar(xi, oth, bottom=[b + h for b, h in zip(b2_, hd)], color=GRAY, label="Embedding, norms, glue", **kw)
for i in xi:
    ax.text(i, fullm[i] / 1e3 + 0.04, f"{fullm[i] / 1e3:.2f} J", ha="center", va="bottom", fontsize=8.5, color=INK)
ax.set_xticks(list(xi), toks)
ax.set_ylim(0, 2.8)
style(ax, "Prompt length (tokens)", "Energy per decision (J)")
ax.legend(frameon=False, fontsize=8, loc="upper left")
ax.set_title("(a) One decision costs about 1–2 J", fontsize=9.5, color=INK, loc="left")
ax = axs[1]
ax.bar(xi, watts, color=BLUE, width=0.6, edgecolor="white", linewidth=2)
for i in xi:
    ax.text(i, watts[i] + 4, f"{watts[i]} W", ha="center", fontsize=8.5, color=INK)
ax.axhline(300, color=INK2, ls="--", lw=1.2)
ax.text(3.3, 306, "300 W board limit", ha="right", fontsize=8.5, color=INK2)
ax.axhline(297, color=BLUE, ls=":", lw=0)
ax.set_xticks(list(xi), toks)
ax.set_ylim(0, 330)
style(ax, "Prompt length (tokens)", "Average GPU power during a decision (W)")
ax.set_title("(b) …and the GPU is mostly waiting (≈16 ms, launch-bound)", fontsize=9.5, color=INK, loc="left")
save(fig, "fig8_laya_decision_model.png")
