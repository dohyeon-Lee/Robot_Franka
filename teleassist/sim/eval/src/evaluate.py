"""One saved actor, driven without noise, with the human's trust at the time it was saved."""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "train" / "src"))
from agent import Driver, make_actor        # noqa: E402  (the training code defines the world and the policy)
from learn import MOVING, steered           # noqa: E402
from observation import Observer, observation_size   # noqa: E402
from world import EPISODE_STEPS, World      # noqa: E402

SEED = 1000                                 # Every evaluation sees the same layouts: seeds from here on


def histories(settings):
    """Steps of the action and the state history; older checkpoints have no state_history."""
    return settings.get("history", 8), settings.get("state_history")


def load(path, index):
    run = torch.load(path, weights_only=False)
    saved = run["saved"][index]
    chunk = run["settings"].get("chunk", False)     # Older checkpoints have no chunk
    actor = make_actor(observation_size(*histories(run["settings"])), chunk, run["settings"].get("diffusion", False))
    actor.load_state_dict(saved["actor"])
    driver = Driver(actor.eval(), chunk, run["settings"].get("execute", 4))
    driver.updates = saved["updates"]
    return run, saved, driver


def evaluate(path, index, steps, layouts, filmed, every=None):
    """Scores of saved actor `index` of one training run over `layouts` runs of `steps` steps, each with
    other cups and plates, and a film of the first `filmed` steps.

    every: None for the scripted human with its trust at saving time, n for a VLA-like planner every n steps.
    """
    torch.set_num_threads(1)
    torch.manual_seed(SEED)                 # The diffusion policy samples
    run, saved, driver = load(path, index)
    steering = path_m = turn = pulls = 0.0
    offsets, film, trust, done = [], [], [], 0
    for count in range(layouts * steps):
        if count % steps == 0:
            world = World(SEED + count // steps, saved["trust"], every, run["settings"].get("human"))
            observer = Observer(world, *histories(run["settings"]))
            driver.reset()
        elif count % steps % EPISODE_STEPS == 0:
            world.reset()
            observer.clear(world)
            driver.reset()
        result = world.step(*driver.decide(observer.vector(world)))
        observer.add(world, result)
        moved, turned = np.linalg.norm(result["human"][:3]), np.linalg.norm(result["human"][3:])
        acting = steered(result)
        steering, pulls = steering + acting, pulls + result["pull"]
        path_m, turn = path_m + moved * (moved > MOVING[0]), turn + turned * (turned > MOVING[1])
        offsets.append(np.linalg.norm(world.offset))
        if count < filmed:
            film.append({"hand": world.position.copy(), "matrix": world.matrix.copy(), "gello": world.gello[0].copy(),
                         "cup": world.cup.copy(), "grasp": world.grasp.copy(), "plate": world.plate.copy(),
                         "closed": world.closed, "human": acting, "done": world.done})
        if count % steps == steps - 1:
            done, trust = done + world.done, [*trust, float(world.human.trust)]
    steps, cups, done = layouts * steps, done, max(done, 1)
    scores = {"step": saved["step"], "cups_per_minute": cups * 900 / steps, "seconds_per_cup": steps / 15 / done,
              "steering_share": steering / steps, "steering_s": steering / 15 / done, "path_cm": path_m * 100 / done, "turn_deg": np.degrees(turn) / done,
              "pulls": pulls / done, "trust": float(np.mean(trust)), "offset_cm": float(np.median(offsets)) * 100}
    return Path(path).parent.name, run["seed"], index, every, scores, film
