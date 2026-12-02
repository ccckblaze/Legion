#!/usr/bin/env python3
"""The mixed-shape band, priced in real tokens: retention, where the wall goes, and why cards do not help.

Every number is measured on 2026-12-03: the four agentmix arms (B5-B8, 4 cards, 4x131,072 deep
streams resident, cold arrivals) and the dev prefill ladder plus the concurrency probe (2 cards).
Sources: docs/ac922-decode-window-anatomy.md 43.2/43.3/43.9 and 44, archives under
/data/work/boot-archive/AM-20261203/, /data/work/ps-dev3.log, /data/work/ps-conc2.log.

Why a new figure: the arms were labelled by the harness's *nominal* arrival size, which is 1.324x off
in tokens, so the supply axis here uses the engine's own prompt_tokens.  On that axis retention is a
straight line in the operating region that floors near 15% once supply reaches capacity - and
capacity does not move with cards, with in-flight prompts, or with chunk size.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

try:
    from matplotlib import font_manager
    for c in ("/System/Library/Fonts/PingFang.ttc", "/System/Library/Fonts/Helvetica.ttc"):
        font_manager.fontManager.addfont(c)
except Exception:
    pass
plt.rcParams["font.family"] = ["PingFang SC", "Heiti SC", "Arial Unicode MS", "sans-serif"]
plt.rcParams["axes.unicode_minus"] = False

BG, INK, SUB = "#fbfbfd", "#15161a", "#4a4d55"
DEEP, ARR, CAP, FLAT = "#1b2430", "#d94f3d", "#3aa6dd", "#b9c0c9"

CAP_RATE = 1075.0
FLOOR = 14.8
ARMS = [                      # name, real arrival tokens, period s, quiet band, arrivals band, micro
    ("B5", 10847, 10.0, 113.2, 18.0, 2048),
    ("B6", 10847, 10.0, 112.0, 18.4, 4096),
    ("B7", 10847, 30.0, 112.5, 83.8, 4096),
    ("B8", 12204, 9.0, 113.3, 16.7, 2048),
]

fig, axes = plt.subplots(1, 3, figsize=(19.0, 6.9), dpi=160,
                         gridspec_kw={"width_ratios": [1.10, 0.92, 1.02]})
fig.patch.set_facecolor(BG)
fig.suptitle("AC922 / Legion 4 卡混窗带：深窗 tg 的钱在冷到站的供给率上，不在卡数、在飞请求数或 chunk 大小上"
             "（2026-12-03，4×131,072 常驻 + 冷到站）",
             fontsize=13.2, color=INK, fontweight="bold", y=0.972)


def style(ax, title, ylab, xlab):
    ax.set_facecolor(BG)
    ax.set_title(title, fontsize=11.6, color=INK, pad=12, fontweight="bold", loc="left")
    ax.set_ylabel(ylab, fontsize=9.8, color=SUB)
    ax.set_xlabel(xlab, fontsize=9.6, color=SUB)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#d6d8dd")
    ax.tick_params(colors=SUB, labelsize=9.4)
    ax.grid(axis="y", color="#e7e9ee", lw=0.9)
    ax.set_axisbelow(True)


# ---------------------------------------------------------------- panel 1
ax = axes[0]
xs = np.linspace(0, 1500, 300)
ax.plot(xs, np.maximum(100.0 - 85.0 * xs / CAP_RATE, FLOOR), color=FLAT, lw=1.9, ls="--", zorder=1)
ax.axvline(CAP_RATE, color=CAP, lw=1.2, ls=":", zorder=1)
labels = {"B5": "B5 + B6  10,847 tok/每 10 s\nmicro 2048 与 4096 → 15.9% 与 16.4%\n（chunk 大小不改变保留率）",
          "B7": "B7  10,847 tok/每 30 s\nmicro 4096",
          "B8": "B8  12,204 tok/每 9 s\nmicro 2048 · ρ = 1.26", "B6": None}
offs = {"B5": (-14, 16), "B6": (0, 0), "B7": (14, 8), "B8": (16, -6)}
for nm, tok, ev, q, a, mc in ARMS:
    sx, ry = tok / ev, 100.0 * a / q
    ax.scatter([sx], [ry], s=155, color=ARR if ry < 40 else DEEP, zorder=3,
               edgecolor="white", lw=1.4)
    if labels[nm]:
        ax.annotate(labels[nm], (sx, ry), textcoords="offset points", xytext=offs[nm],
                    fontsize=8.4, color=INK, ha="left" if offs[nm][0] > 0 else "right")
ax.axhline(75, color="#e3e5ea", lw=1.0)
ax.text(1490, 77, "保带 75% ⇒ 供给 ≤ ~360 tok/s", fontsize=9.2, color=SUB, ha="right")
ax.axhline(FLOOR, color="#e3e5ea", lw=1.0)
ax.text(18, 4.5, "ρ≥1 后见底在 ~15%：那是 decode 骑在 prompt 步里白拿的部分（三点 14.8-16.4%）",
        fontsize=8.8, color=SUB)
ax.text(CAP_RATE + 20, 96, "容量 1,075 tok/s\n（ρ = 供给 ÷ 容量）", color=CAP, fontsize=8.8, va="top")
style(ax, "① 带保留率 = 冷到站供给的线性函数，ρ≥1 后见底",
      "到站窗带速率 ÷ 同 boot 静默窗带速率 (%)", "真实冷 token 供给 (tok/s) = 到站 prompt_tokens ÷ 到站间隔")
ax.set_xlim(0, 1520)
ax.set_ylim(0, 108)

# ---------------------------------------------------------------- panel 2
ax = axes[1]
rows = [("B5  arrivals\nmicro 2048 · 每 10 s", 17.20, 69.14, 18.0),
        ("B7  arrivals\nmicro 4096 · 每 30 s", 85.32, 30.92, 83.8)]
y = np.arange(2)
ax.barh(y, [r[1] for r in rows], color=DEEP, height=0.46, label="解码墙钟")
ax.barh(y, [r[2] for r in rows], left=[r[1] for r in rows], color=ARR, height=0.46,
        label="预填充墙钟")
for i, (nm, d, p, band) in enumerate(rows):
    ax.text(d / 2, i, "%.1f s\n带 %.1f tok/s" % (d, band), va="center", ha="center",
            color="white", fontsize=9.4, fontweight="bold")
    ax.text(d + p / 2, i, "%.1f s\n(%.0f%%)" % (p, 100 * p / (d + p)), va="center", ha="center",
            color="white", fontsize=9.4, fontweight="bold")
ax.set_yticks(y)
ax.set_yticklabels([r[0] for r in rows], fontsize=9.4, color=INK)
ax.invert_yaxis()
ax.set_xlim(0, 125)
style(ax, "② 带掉的量 = 被 prefill 占走的墙钟（同 boot 配对）", "窗墙钟 (s)", "")
ax.set_xlabel("B5 窗 90.2 s · B7 窗 120.3 s，两行都是同一 boot 的 arrivals 相", fontsize=9.2, color=SUB)
ax.legend(frameon=False, fontsize=9.4, loc="lower right", ncols=2)

# ---------------------------------------------------------------- panel 3
ax = axes[2]
names = ["2 卡\n串行\n(dev 空载阶梯)", "2 卡\n2 条同时在飞\n(prefillconc)",
         "4 卡\n混窗带内\n(per-request)", "4 卡\n真实流量日志\n(未核旗标)"]
vals = [945, 902, 1075, 1254]
err = [30, 20, 60, 120]
x = np.arange(4)
ax.bar(x, vals, width=0.6, color=[DEEP, DEEP, ARR, "#8f97a3"], yerr=err, capsize=4,
       error_kw=dict(ecolor="#c3c8d0", lw=1.2))
for xi, v in zip(x, vals):
    ax.text(xi, v + 95, "%d" % v, ha="center", fontsize=10.4, color=INK, fontweight="bold")
ax.axhline(1890, color=CAP, ls=":", lw=1.3)
ax.text(3.45, 1935, "若卡数买到线性：1,890", color=CAP, fontsize=8.8, ha="right")
ax.annotate("", xy=(2.62, 1480), xytext=(0.38, 1480), arrowprops=dict(arrowstyle="->", color=SUB, lw=1.1))
ax.text(1.5, 1520, "翻倍卡数 +14%（带内）/ +33%（空载上界）\n在飞请求数 ×2 → −5%\nchunk 2048 ↔ 4096 → 0%",
        ha="center", fontsize=9.0, color=SUB)
ax.set_xticks(x)
ax.set_xticklabels(names, fontsize=8.8, color=INK)
style(ax, "③ 冷 prefill 是一根全局管子：三个并行维度都已耗尽", "冷 prefill 速率 (tok/s)",
      "同一模型、同一 bin-ff；纵轴等价于每 token 的串行成本 1/C")
ax.set_ylim(0, 2050)
ax.set_xlim(-0.62, 3.62)

fig.text(0.012, 0.038,
         "口径：到站 token 取引擎自己的 prompt_tokens（夹具标称偏小 1.324×，§43.9）。容量 1,075 tok/s = "
         "10,847 tok ÷ 10.09 s 与 12,204 tok ÷ 10.52 s 两个 per-request 实测；阶梯拟合 t = −0.045 + 1.0933 ms/token × N（RMS 0.50 s），"
         "叠加每块固定成本的最佳 F = 0.00 s ⇒ 尾块不付整块的钱，`--long-micro-even` 判负。",
         fontsize=8.8, color=SUB)
fig.text(0.012, 0.012, "来源：boot-archive/AM-20261203/{am-B5..am-B8}、ps-dev3.log、ps-conc2.log、"
                       "legion-4-20261201-{103529,122539,151812}.log（eval/pfrate.py）；文档 §43.9 与 §44。",
         fontsize=8.4, color="#8b909a")
fig.tight_layout(rect=(0, 0.058, 1, 0.945))
out = __file__.replace("eval/plot-mixedband.py", "docs/ac922-mixedband-2026-12-03.png")
fig.savefig(out, facecolor=BG)
print("wrote", out)
