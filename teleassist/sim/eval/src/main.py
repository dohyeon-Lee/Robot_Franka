"""Evaluates every actor in train/checkpoints/<variant>/ and writes outputs/<variant>/.

    outputs/<variant>/summary.md     before and after learning, mean and per seed
    outputs/<variant>/while_training/  curves.png: scores while learning (time per cup first), and movies of
                                       the first seed with the human, one per `movie_every_min` of learning
    outputs/<variant>/with_vla/        <m>min/: after m min of learning (`vla_at_min`), scores.png: time per cup
                                       with each VLA-like planner and none at all, and movies of the first seed
    outputs/<variant>/results.json   every score
    outputs/comparison.md, .png      only when there is more than one variant
"""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path

import torch
import yaml

import draw
from evaluate import evaluate

EVAL = Path(__file__).resolve().parents[1]
CHECKPOINTS = EVAL.parent / "train" / "checkpoints"
OUTPUTS = EVAL / "outputs"
ORDER = ["imitation", "imitation_rl", "rl"]


def variants():
    """{variant: checkpoint paths}, in the usual order."""
    found = {folder.name: sorted(folder.glob("seed*.pt")) for folder in CHECKPOINTS.glob("*") if folder.is_dir()}
    found = {name: paths for name, paths in found.items() if paths}
    return dict(sorted(found.items(), key=lambda item: (ORDER.index(item[0]) if item[0] in ORDER else len(ORDER),
                                                        item[0])))


def main():
    parser = argparse.ArgumentParser(description="Evaluate trained policies (settings: eval/config.yaml)")
    parser.add_argument("--variant", nargs="+", help="evaluate only these folders of train/checkpoints (default: all)")
    args = parser.parse_args()
    config = yaml.safe_load((EVAL / "config.yaml").read_text())
    found = variants()
    if args.variant:
        unknown = set(args.variant) - set(found)
        if unknown:
            raise SystemExit(f"no checkpoints for: {', '.join(sorted(unknown))}")
        found = {name: found[name] for name in args.variant}
    if not found:
        raise SystemExit(f"No trained policy in {CHECKPOINTS}. Run ../train/run.sh first")
    filmed, film_every = config["movie_seconds"] * 15, config["movie_every_min"] * 900

    jobs = []
    for paths in found.values():
        steps = [saved["step"] for saved in torch.load(paths[0], weights_only=False)["saved"]]    # From 0
        jobs += [(path, index, filmed if path == paths[0] and step % film_every == 0 else 0, None)
                 for path in paths for index, step in enumerate(steps)
                 if step % (config["curve_every_min"] * 900) == 0 or index >= len(steps) - 2]
        # After some learning only: before it the residual is zero and the planner alone moves 1 step in n.
        # every 0 is no planner at all, the residual alone.
        jobs += [(path, steps.index(minute * 900), filmed if path == paths[0] else 0, every)
                 for minute in config["vla_at_min"] if minute * 900 in steps
                 for every in [0, *config["vla_every"]] for path in paths]

    runs, planned, films = {}, {}, {}
    with ProcessPoolExecutor(config["workers"], mp_context=get_context("spawn")) as pool:
        futures = [pool.submit(evaluate, path, index, config["steps"], config["layouts"], film, every) for path, index, film, every in jobs]
        for done, future in enumerate(as_completed(futures), 1):
            name, seed, index, every, scores, film = future.result()
            if every is None:
                runs.setdefault(name, {}).setdefault(seed, {})[index] = scores
            else:
                planned.setdefault(name, {}).setdefault(scores["step"] // 900, {}).setdefault(every, []).append(scores)
            if film:
                minutes = f"{scores['step'] // 900:02d}min"
                file = (f"while_training/{minutes}" if every is None else
                        f"with_vla/{minutes}/{f'every{every:02d}' if every else 'no_vla'}")
                films.setdefault(name, []).append((file, every, scores["step"], film))
            print(f"\revaluated {done}/{len(futures)}", end="", flush=True)
    print()

    all_runs = []
    for name in found:
        folder = OUTPUTS / name
        for old in [*folder.glob("*.png"), *folder.glob("**/*.gif"), *folder.glob("*/**/*.png")]:
            old.unlink()
        (folder / "while_training").mkdir(parents=True, exist_ok=True)
        for minute in planned.get(name, {}):
            (folder / "with_vla" / f"{minute:02d}min").mkdir(parents=True, exist_ok=True)
        named = [{"name": name, "seed": seed, "curve": [curve[i] for i in sorted(curve)]}
                 for seed, curve in sorted(runs[name].items())]
        all_runs += named
        (folder / "results.json").write_text(json.dumps(named, indent=1))
        draw.summary(named, planned.get(name, {}), folder / "summary.md",
                     f"{config['layouts']} x {config['steps'] / 900:.0f} min")
        draw.curves(named, folder / "while_training" / "curves.png")
        for minute, by_planner in planned.get(name, {}).items():
            draw.planners(by_planner, minute, folder / "with_vla" / f"{minute:02d}min" / "scores.png")
        for file, every, step, film in films.get(name, []):
            who = ("human" if every is None else f"VLA-like planner every {every} steps" if every
                   else "no planner, residual alone")
            draw.movie([(f"{name} - {step / 900:.0f} min of learning - {who}", film)], folder / f"{file}.gif")
        print((folder / "summary.md").read_text())
    if len(found) > 1:
        draw.comparison_table(all_runs, OUTPUTS / "comparison.md")
        draw.comparison(all_runs, OUTPUTS / "comparison.png")
        print((OUTPUTS / "comparison.md").read_text())
    print(f"results: {OUTPUTS}")


if __name__ == "__main__":
    main()
