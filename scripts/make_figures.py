"""Figures for BLOG.md.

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
