"""Summary table, comparison figures and a movie of the final policy."""
import imageio.v2 as imageio
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import PercentFormatter

for font in font_manager.findSystemFonts():
    if "NotoSansCJK-Regular" in font or "NanumGothic.ttf" in font:
        font_manager.fontManager.addfont(font)
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=font).get_name()
        break
INK, MUTED, GRID, SURFACE = "#0b0b0b", "#6b6a64", "#e4e3de", "#fcfcfb"
BLUE, ORANGE = "#2a78d6", "#eb6834"
plt.rcParams.update({"axes.unicode_minus": False, "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
                     "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": INK,
                     "axes.edgecolor": GRID, "axes.spines.top": False, "axes.spines.right": False, "font.size": 10})

PANELS = [("steering_s", "컵 하나에 조종한 시간 (초)"), ("steering_share", "조종한 시간 비율"),
          ("cups_per_minute", "분당 옮긴 컵"), ("trust", "사람의 신뢰")]
SHARES = ("steering_share", "trust")


def groups(runs):
    result = {}
    for run in runs:
        result.setdefault(run["name"], []).append(run["curve"])
    return result


def table(runs, path):
    """The last two evaluations of every seed, averaged."""
    lines = ["| 설정 | " + " | ".join(label for _, label in PANELS) + " | 보정 크기 |", "|---" * (len(PANELS) + 2) + "|"]

    def row(name, evaluations):
        values = {key: np.mean([evaluation[key] for evaluation in evaluations]) for key in evaluations[0]}
        cells = [f"{values[key]:.0%}" if key in SHARES else f"{values[key]:.1f}" for key, _ in PANELS]
        lines.append(f"| {name} | " + " | ".join(cells) + f" | {values['offset_cm']:.0f} cm |")

    row("학습 전", [run["curve"][0] for run in runs])
    for name, curves in groups(runs).items():
        row(name, [evaluation for curve in curves for evaluation in curve[-2:]])
    path.write_text("\n".join(lines) + "\n")


def comparison(runs, path):
    """One dot per seed, a bar for the mean, a dashed line for before learning."""
    named = groups(runs)
    figure, axes = plt.subplots(1, len(PANELS), figsize=(14, 1.6 + 0.42 * len(named)), sharey=True)
    for axis, (key, label) in zip(axes, PANELS):
        for y, curves in enumerate(named.values()):
            values = [np.mean([evaluation[key] for evaluation in curve[-2:]]) for curve in curves]
            axis.barh(y, np.mean(values), height=0.5, color=BLUE)
            axis.plot(values, [y] * len(values), "o", color=INK, markeredgecolor=SURFACE, markersize=6)
        axis.axvline(runs[0]["curve"][0][key], color=MUTED, linestyle="--", linewidth=1)
        axis.set_title(label, fontsize=10, loc="left")
        axis.grid(axis="x", color=GRID)
        axis.set_axisbelow(True)
        axis.set_xlim(left=0)
        if key in SHARES:
            axis.set_xlim(0, 1)
            axis.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    axes[0].set_yticks(range(len(named)), list(named))
    axes[0].invert_yaxis()
    figure.text(0.01, 0.01, "막대: 평균   점: 시드별 결과   점선: 학습 전", color=MUTED, fontsize=9)
    figure.tight_layout(rect=(0, 0.04, 1, 1))
    figure.savefig(path, dpi=130)
    plt.close(figure)


def curves(runs, path):
    """One row per setting, one column per measure; thin lines are single seeds."""
    named = groups(runs)
    figure, axes = plt.subplots(len(named), len(PANELS), figsize=(14, 1.9 * len(named) + 0.6),
                                sharex=True, sharey="col", squeeze=False)
    for row, (name, items) in zip(axes, named.items()):
        minutes = [evaluation["step"] / 900 for evaluation in items[0]]
        for axis, (key, label) in zip(row, PANELS):
            values = np.array([[evaluation[key] for evaluation in item] for item in items])
            axis.plot(minutes, values.T, color=BLUE, linewidth=1, alpha=0.4)
            axis.plot(minutes, values.mean(0), color=BLUE, linewidth=2)
            axis.grid(color=GRID)
            axis.set_ylim(bottom=0)
            if key in SHARES:
                axis.set_ylim(0, 1)
                axis.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        row[0].set_ylabel(name, color=INK, fontsize=10)
    for axis, (_, label) in zip(axes[0], PANELS):
        axis.set_title(label, fontsize=10, loc="left")
    figure.supxlabel("학습에 쓴 조종 시간 (분)", color=MUTED, fontsize=10)
    figure.tight_layout()
    figure.savefig(path, dpi=110)
    plt.close(figure)


def movie(parts, path):
    """Films one after another, seen from the top and the side at real speed."""
    figure, axes = plt.subplots(1, 2, figsize=(8, 4.3), dpi=80)
    figure.text(0.02, 0.02, "파랑: 로봇 손   주황: 컵   회색 원: 접시   ×: GELLO 위치", fontsize=8, color=MUTED)
    frames = []
    for title, frame in ((title, frame) for title, film in parts for frame in film[::2]):
        for axis, (a, b), name in zip(axes, ((0, 1), (0, 2)), ("위에서 본 모습", "옆에서 본 모습")):
            axis.clear()
            axis.set(xlim=(-0.32, 0.32), ylim=(-0.32, 0.32) if b == 1 else (-0.02, 0.32), xticks=[], yticks=[])
            axis.set_aspect("equal")
            axis.set_title(name, fontsize=9, color=MUTED, loc="left")
            plate, cup, hand = frame["plate"], frame["cup"], frame["hand"]
            if b == 1:
                axis.add_patch(plt.Circle(plate[:2], 0.05, facecolor=GRID, edgecolor=MUTED))
            else:
                axis.axhline(0, color=MUTED, linewidth=1)
                axis.plot([plate[0] - 0.05, plate[0] + 0.05], [0.004, 0.004], color=MUTED, linewidth=4)
            handle = frame["grasp"][:, 1] * 0.03
            axis.plot([cup[a] - handle[a], cup[a] + handle[a]], [cup[b] - handle[b], cup[b] + handle[b]],
                      color=ORANGE, linewidth=2)
            axis.plot(cup[a], cup[b], "o", color=ORANGE, markersize=13)
            axis.plot(frame["gello"][a], frame["gello"][b], "x", color=MUTED, markersize=8)
            # The two fingers open along the hand's y axis.
            side = frame["matrix"][:, 1] * (0.018 if frame["closed"] else 0.035)
            axis.plot([hand[a] - side[a], hand[a] + side[a]], [hand[b] - side[b], hand[b] + side[b]],
                      "-o", color=BLUE, linewidth=2, markersize=5)
        figure.suptitle(f"{title}    옮긴 컵 {frame['done']}개    사람: {'조종 중' if frame['human'] else '-'}",
                        fontsize=11, x=0.02, ha="left")
        figure.canvas.draw()
        frames.append(np.asarray(figure.canvas.buffer_rgba())[..., :3].copy())
    plt.close(figure)
    imageio.mimsave(path, frames, duration=2 / 15, loop=0)
