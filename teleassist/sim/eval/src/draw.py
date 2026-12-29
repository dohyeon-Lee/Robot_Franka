"""Summary table, comparison figures and a movie of the final policy."""
import imageio.v2 as imageio
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

INK, MUTED, GRID, SURFACE = "#0b0b0b", "#6b6a64", "#e4e3de", "#fcfcfb"
BLUE, ORANGE = "#2a78d6", "#eb6834"
plt.rcParams.update({"axes.unicode_minus": False, "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
                     "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": INK,
                     "axes.edgecolor": GRID, "axes.spines.top": False, "axes.spines.right": False, "font.size": 10})

PANELS = [("seconds_per_cup", "Time per cup (s)"), ("steering_s", "Steering per cup (s)"),
          ("steering_share", "Share of time steered"), ("trust", "Human trust")]
SHARES = ("steering_share", "trust")


def groups(runs):
    result = {}
    for run in runs:
        result.setdefault(run["name"], []).append(run["curve"])
    return result


ARROWS = {"seconds_per_cup": " (lower is better)", "steering_s": " (lower is better)", "steering_share": " (lower is better)"}
EXPLAINED = [
    "Time per cup: evaluation time over cups placed, so the time until each success. The main score "
    "(no cup at all counts as the whole evaluation).",
    "Steering per cup: seconds in which the human moved the arm or pulled the trigger, per cup placed.",
    "Share of time steered: the same seconds over the whole evaluation.",
    "Human trust: how often the policy was already doing what was needed; a trusting human waits up to 2 s.",
    "Offset: median distance between the robot and GELLO, from the accumulated residual.",
]


def score_table(rows):
    """rows: (label, evaluations). Each cell is the mean over the evaluations."""
    lines = ["| | " + " | ".join(label + ARROWS.get(key, "") for key, label in PANELS) + " | Offset |",
             "|---" + "|---:" * (len(PANELS) + 1) + "|"]
    for label, evaluations in rows:
        values = {key: np.mean([evaluation[key] for evaluation in evaluations]) for key in evaluations[0]}
        cells = [f"{values[key]:.0%}" if key in SHARES else f"{values[key]:.1f}" for key, _ in PANELS]
        lines.append(f"| {label} | " + " | ".join(cells) + f" | {values['offset_cm']:.0f} cm |")
    return lines


def after(curve):
    """The last two evaluations, so one lucky evaluation counts less."""
    return curve[-2:]


def summary(runs, planned, path, length):
    """One variant: before and after learning, the mean of the seeds and every seed."""
    minutes = runs[0]["curve"][-1]["step"] / 900
    rows = [("Before learning", [run["curve"][0] for run in runs]),
            ("**After learning**", [evaluation for run in runs for evaluation in after(run["curve"])])]
    rows += [(f"seed {run['seed']}", after(run["curve"])) for run in runs]
    lines = [f"# {runs[0]['name']}", "",
             f"{len(runs)} seeds, each learning for {minutes:.0f} min. Every saved policy drives for "
             f"{length} without noise, each time with other cups; \"after\" is the mean of the last two.", "",
             *score_table(rows), "", *[f"- {line}" for line in EXPLAINED]]
    if planned:
        for minute in sorted(planned):
            lines += ["", *planner_table(planned[minute], minute, length)]
    path.write_text("\n".join(lines) + "\n")


def planner_order(planned):
    return sorted(planned, key=lambda every: every or float("inf"))


def planner_label(every):
    return f"every {every} steps ({15 / every:.0f} Hz)" if every else "never (residual alone)"


def planner_table(planned, minute, length):
    """planned: {every: [scores after `minute` min of learning]}."""
    lines = [f"## With a VLA-like planner instead of the human, after {minute} min of learning", "",
             "Every n steps the planner gives the right motion and gripper for that moment, without looking at the "
             f"residual; in between it gives nothing. The same {length} for every row.", "",
             "| Planner | Time per cup (lower is better) | Gripper fixes per cup | Offset |",
             "|---|---:|---:|---:|"]
    for every in planner_order(planned):
        mean = lambda key: np.mean([scores[key] for scores in planned[every]])
        lines.append(f"| {planner_label(every)} | {mean('seconds_per_cup'):.0f} s | {mean('pulls'):.1f} "
                     f"| {mean('offset_cm'):.0f} cm |")
    lines += ["", "- Gripper fixes per cup: trigger pulls by the planner per cup placed; 2 means the planner did "
              "every close and open itself."]
    return lines


def comparison_table(runs, path):
    rows = [("Before learning", [run["curve"][0] for run in runs])]
    rows += [(name, [evaluation for curve in curves for evaluation in after(curve)]) for name, curves in groups(runs).items()]
    lines = ["# Comparison after learning", "", *score_table(rows), "", *[f"- {line}" for line in EXPLAINED]]
    path.write_text("\n".join(lines) + "\n")


def comparison(runs, path):
    """One dot per seed, a bar for the mean, a dashed line for before learning."""
    named = groups(runs)
    figure, axes = plt.subplots(1, len(PANELS), figsize=(14, 1.6 + 0.42 * len(named)), sharey=True)
    for axis, (key, label) in zip(axes, PANELS):
        for y, curves in enumerate(named.values()):
            values = [np.mean([evaluation[key] for evaluation in after(curve)]) for curve in curves]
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
    figure.text(0.01, 0.01, "Bar: mean   Dots: seeds   Dashed: before learning", color=MUTED, fontsize=9)
    figure.tight_layout(rect=(0, 0.04, 1, 1))
    figure.savefig(path, dpi=130)
    plt.close(figure)


def planners(planned, minute, path):
    """Time per cup after `minute` min of learning, one bar per planner; dots are seeds."""
    everys = planner_order(planned)
    figure, axis = plt.subplots(figsize=(7, 0.9 + 0.55 * len(everys)))
    for y, every in enumerate(everys):
        values = [scores["seconds_per_cup"] for scores in planned[every]]
        axis.barh(y, np.mean(values), height=0.5, color=BLUE)
        axis.plot(values, [y] * len(values), "o", color=INK, markeredgecolor=SURFACE, markersize=6)
    axis.set_title(f"Time per cup after {minute} min of learning (s), lower is better", fontsize=10, loc="left")
    axis.grid(axis="x", color=GRID)
    axis.set_axisbelow(True)
    axis.set_xlim(left=0)
    axis.set_yticks(range(len(everys)), [planner_label(every) for every in everys])
    axis.invert_yaxis()
    figure.text(0.01, 0.01, "Bar: mean   Dots: seeds", color=MUTED, fontsize=9)
    figure.tight_layout(rect=(0, 0.06, 1, 1))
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
    figure.supxlabel("Teleoperation used for learning (min)", color=MUTED, fontsize=10)
    figure.tight_layout()
    figure.savefig(path, dpi=110)
    plt.close(figure)


def movie(parts, path):
    """Films one after another at real speed: from the top, and in 3D from the front left."""
    figure = plt.figure(figsize=(9, 4.5), dpi=80)
    top = figure.add_subplot(1, 2, 1)
    space = figure.add_subplot(1, 2, 2, projection="3d")
    figure.text(0.02, 0.02, "Blue: robot hand   Orange: cup   Grey circle: plate   x: GELLO", fontsize=8, color=MUTED)
    rim = np.linspace(0, 2 * np.pi, 40)
    frames = []
    for title, frame in ((title, frame) for title, film in parts for frame in film[::2]):
        plate, cup, hand, gello = frame["plate"], frame["cup"], frame["hand"], frame["gello"]
        handle = frame["grasp"][:, 1] * 0.03
        # The two fingers open along the hand's y axis.
        side = frame["matrix"][:, 1] * (0.018 if frame["closed"] else 0.035)
        fingers = np.array([hand - side, hand + side])
        circle = plate + 0.05 * np.stack([np.cos(rim), np.sin(rim), 0 * rim], 1)

        top.clear()
        top.set(xlim=(-0.32, 0.32), ylim=(-0.32, 0.32), xticks=[], yticks=[])
        top.set_aspect("equal")
        top.set_title("Top", fontsize=9, color=MUTED, loc="left")
        top.fill(circle[:, 0], circle[:, 1], facecolor=GRID, edgecolor=MUTED)
        top.plot([cup[0] - handle[0], cup[0] + handle[0]], [cup[1] - handle[1], cup[1] + handle[1]],
                 color=ORANGE, linewidth=2)
        top.plot(cup[0], cup[1], "o", color=ORANGE, markersize=13)
        top.plot(gello[0], gello[1], "x", color=MUTED, markersize=8)
        top.plot(fingers[:, 0], fingers[:, 1], "-o", color=BLUE, linewidth=2, markersize=5)

        space.clear()
        space.set(xlim=(-0.32, 0.32), ylim=(-0.32, 0.32), zlim=(0, 0.32),
                  xticklabels=[], yticklabels=[], zticklabels=[])
        space.set_box_aspect((2, 2, 1))
        space.view_init(elev=22, azim=-60)
        space.set_title("3D", fontsize=9, color=MUTED, loc="left")
        space.plot(*circle.T, color=MUTED)
        space.plot(*np.array([cup - handle, cup + handle]).T, color=ORANGE, linewidth=2)
        space.plot(*cup, "o", color=ORANGE, markersize=10)
        space.plot(*gello, "x", color=MUTED, markersize=8)
        space.plot(*fingers.T, "-o", color=BLUE, linewidth=2, markersize=5)
        # Dotted lines down to the table show the height.
        for point, color in ((hand, BLUE), (cup, ORANGE)):
            space.plot([point[0]] * 2, [point[1]] * 2, [0, point[2]], ":", color=color, linewidth=1)
            space.plot(point[0], point[1], 0, ".", color=color, markersize=4)

        figure.suptitle(f"{title}    cups placed: {frame['done']}    human: {'steering' if frame['human'] else '-'}",
                        fontsize=11, x=0.02, ha="left")
        figure.canvas.draw()
        frames.append(np.asarray(figure.canvas.buffer_rgba())[..., :3].copy())
    plt.close(figure)
    imageio.mimsave(path, frames, duration=2 / 15, loop=0)
