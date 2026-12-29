"""Trains every variant of ../config.yaml for every seed and saves the actors to ../checkpoints/<variant>/."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path

import torch
import yaml

from learn import train

TRAIN = Path(__file__).resolve().parents[1]
CHECKPOINTS = TRAIN / "checkpoints"


def one_run(name, settings, steps, save_every, seed):
    def report(step, steering, trust, updates, age, late):
        weights = "not learning yet" if age is None else f"{updates} updates, weights {age * 1000:.0f} ms old"
        print(f"{name} (seed {seed}) {step / 900:4.0f} min | steering while learning {steering:4.0%} | trust {trust:4.0%}"
              f" | {weights} | late steps {late:.0%}", flush=True)

    saved = train(settings, steps, save_every, seed, report)
    path = CHECKPOINTS / name / f"seed{seed}.pt"
    torch.save({"name": name, "seed": seed, "settings": settings, "saved": saved}, path)
    return path


def main():
    parser = argparse.ArgumentParser(description="Train in the simulation (settings: train/config.yaml)")
    parser.add_argument("--variant", nargs="+", help="train only these variants (default: all in config.yaml)")
    parser.add_argument("--seed", nargs="+", type=int, help="train only these seeds and keep the others")
    args = parser.parse_args()
    seeds = args.seed
    config = yaml.safe_load((TRAIN / "config.yaml").read_text())
    names = args.variant or list(config["variants"])
    unknown = set(names) - set(config["variants"])
    if unknown:
        raise SystemExit(f"not in config.yaml variants: {', '.join(sorted(unknown))}")

    for name in names:
        (CHECKPOINTS / name).mkdir(parents=True, exist_ok=True)
        for old in (CHECKPOINTS / name).glob("seed*.pt"):   # A new training replaces the old one
            if seeds is None or int(old.stem[4:]) in seeds:
                old.unlink()
    jobs = [(name, {**config["base"], **config["variants"][name]}, config["steps"], config["save_every"], seed)
            for name in names for seed in seeds or config["seeds"]]
    with ProcessPoolExecutor(config["workers"], mp_context=get_context("spawn")) as pool:
        for future in as_completed([pool.submit(one_run, *job) for job in jobs]):
            print(f"saved: {future.result()}", flush=True)
    print("\nDone. Evaluate with ../eval/run.sh")


if __name__ == "__main__":
    main()
