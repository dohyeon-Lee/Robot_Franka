"""./run.sh compare | train | draw   (see README.md)"""
import argparse
import json
import pickle
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path

import yaml

import draw
from train import train

ROOT = Path(__file__).parent
RESULTS = ROOT / "results"


def one_run(name, settings, steps, eval_every, seed, folder):
    """Train once; keep the learning curve and a film of every evaluation."""
    def report(row):
        print(f"{name} (seed {seed}) {row['step'] / 900:4.0f}분 | 컵 하나에 조종 {row['steering_s']:4.1f}초 | "
              f"조종 비율 {row['steering_share']:4.0%} | 분당 {row['cups_per_minute']:.1f}개 | "
              f"신뢰 {row['trust']:.0%}", flush=True)

    agent, curve, films = train(settings, steps, eval_every, seed, report)
    path = folder / f"{name.replace(' ', '_')}_seed{seed}.pkl"
    path.write_bytes(pickle.dumps({"films": films, "weights": agent.actor.state_dict()}))
    return {"name": name, "seed": seed, "curve": curve}


def compare(config, names, folder):
    folder.mkdir(parents=True, exist_ok=True)
    jobs = [(name, {**config["base"], **config["variants"][name]}, config["steps"], config["eval_every"], seed, folder)
            for name in names for seed in config["seeds"]]
    runs = []
    with ProcessPoolExecutor(config["workers"], mp_context=get_context("spawn")) as pool:
        for future in as_completed([pool.submit(one_run, *job) for job in jobs]):
            runs.append(future.result())
            (folder / "results.json").write_text(json.dumps(runs, ensure_ascii=False, indent=1))
    (folder / "config.yaml").write_text(yaml.safe_dump(config, allow_unicode=True, sort_keys=False))


def make_movie(folder, name, seed, steps):
    """The same policy before, halfway through and after learning, 20 seconds each."""
    stem = name.replace(" ", "_")
    films = pickle.loads((folder / f"{stem}_seed{seed}.pkl").read_bytes())["films"]
    chosen = (0, len(films) // 2, len(films) - 1)
    (folder / "movies").mkdir(exist_ok=True)
    draw.movie([(f"{name} - 학습 {steps[i] / 900:.0f}분", films[i]) for i in chosen], folder / "movies" / f"{stem}.gif")


def make_figures(folder):
    runs = json.loads((folder / "results.json").read_text())
    order = list(yaml.safe_load((folder / "config.yaml").read_text())["variants"])
    runs.sort(key=lambda run: (order.index(run["name"]), run["seed"]))
    draw.table(runs, folder / "summary.md")
    draw.comparison(runs, folder / "comparison.png")
    draw.curves(runs, folder / "curves.png")
    for run in runs:
        if run["seed"] == runs[0]["seed"]:
            make_movie(folder, run["name"], run["seed"], [row["step"] for row in run["curve"]])
    print((folder / "summary.md").read_text())
    print(f"결과: {folder}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("compare", "train", "draw"))
    parser.add_argument("--name", default=None, help="results/ 아래 폴더 이름")
    parser.add_argument("--variant", default="기본", help="train에서 쓸 설정 이름")
    args = parser.parse_args()
    config = yaml.safe_load((ROOT / "config.yaml").read_text())
    folder = RESULTS / (args.name or ("train" if args.command == "train" else "compare"))
    if args.command != "draw":
        names = [args.variant] if args.command == "train" else list(config["variants"])
        compare(config, names, folder)
    make_figures(folder)


if __name__ == "__main__":
    main()
