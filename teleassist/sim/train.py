"""Online learning while the scripted human steers, with evaluations in between."""
from collections import deque

import numpy as np
import torch

from agent import GAMMA, RETURN_RANGE, Agent
from world import EPISODE_STEPS, FEATURE_SIZE, MAX_STEP, World, limit

LOOKAHEAD = 5
IMITATE_AHEAD = 3             # The motion that follows an observation, averaged
OPPOSITION_WEIGHT = 0.5
TRIGGER_COST = 5.0            # One pull counts like 1/3 s of steering
MOVING = (0.0015, np.radians(0.7))
WARMUP, CRITIC_ONLY, BATCH = 1000, 500, 256
RECENT = 4500                 # Steps (5 min) that make up half of a batch with `recent: true`
HISTORY_BLOCKS = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 10), (10, 15), (15, 30)]    # Steps back


class History:
    """Recent motion: single steps for 0.33 s, then averages up to 2 s."""

    size = len(HISTORY_BLOCKS) * 7

    def __init__(self, seconds):
        self.blocks = HISTORY_BLOCKS if seconds > 0.5 else HISTORY_BLOCKS[:5]
        self.clear()

    def clear(self):
        self.steps = deque([np.zeros(7)] * 30, maxlen=30)    # Newest first

    def add(self, motion, gripper):
        self.steps.appendleft(np.append(motion / MAX_STEP, gripper))

    def vector(self):
        steps, result = np.array(self.steps), np.zeros((len(HISTORY_BLOCKS), 7))
        for index, (start, end) in enumerate(self.blocks):
            result[index] = steps[start:end].mean(0)
        return result.ravel()


class Observer:
    """Feature, proprio, executed motion and optionally the human motion as one vector."""

    def __init__(self, settings):
        self.executed, self.human = History(settings["history_s"]), History(2.0)
        self.use_human = settings["human_input"] != "none"
        self.human_slice = slice(FEATURE_SIZE + 16 + History.size, FEATURE_SIZE + 16 + 2 * History.size)
        self.size = self.human_slice.stop

    def clear(self):
        self.executed.clear()
        self.human.clear()

    def add(self, result):
        self.executed.add(result["total"], result["closed"])
        self.human.add(result["human"], result["pull"])

    def vector(self, world):
        human = self.human.vector() if self.use_human else np.zeros(History.size)
        return np.concatenate([world.feature(), world.proprio(), self.executed.vector(), human]).astype(np.float32)


class Noise:
    """Walks between random points near zero, so it never pushes the robot away for good."""

    def __init__(self, random, millimetres):
        self.size = np.array([millimetres / 1000] * 3 + [np.radians(0.4 * millimetres)] * 3)
        self.random, self.position, self.target, self.left = random, np.zeros(6), np.zeros(6), 0

    def step(self):
        if self.left == 0:
            self.target, self.left = self.random.normal(0, 1, 6) * self.size, self.random.integers(3, 9)
        step = (self.target - self.position) / self.left
        step = np.concatenate([limit(step[:3], MAX_STEP[0]), limit(step[3:], MAX_STEP[3])])
        self.position, self.left = self.position + step, self.left - 1
        return step


class Memory:
    """Rows in time order. Transition i: observation i, action in row i+1, judged by rows i+2 and later."""

    def __init__(self, size, capacity, settings):
        self.move_cost, self.recent = settings["move_cost"], settings["recent"]
        self.clean = settings["clean_target"]
        self.count, self.choices = 0, []
        self.observation = np.zeros((capacity, size), np.float32)
        self.human, self.action, self.wanted = np.zeros((3, capacity, 7), np.float32)
        self.requested, self.episode, self.reward = np.zeros((3, capacity), np.float32)
        self.policy_change = None     # Row in which the policy last changed the gripper

    def add(self, observation, result, requested, noise, episode):
        i = self.count
        self.observation[i] = observation
        self.human[i] = np.append(result["human"] / MAX_STEP, result["pull"])
        self.action[i] = np.append(result["residual"] / MAX_STEP, result["closed"])
        # What really happened, human and residual together, is what the policy should do by itself.
        self.wanted[i] = np.append((result["total"] - self.clean * noise) / MAX_STEP, result["closed"])
        self.requested[i] = np.mean((requested / MAX_STEP) ** 2) * 3
        self.episode[i] = episode
        if result["changed_by"] == "policy":
            self.policy_change = i
        elif result["changed_by"] == "human":
            # What the human undid was never right: imitate the corrected gripper instead.
            if self.policy_change is not None and self.episode[self.policy_change] == episode:
                self.wanted[self.policy_change:i, 6] = result["closed"]
            self.policy_change = None
        self.count += 1
        decision = i - LOOKAHEAD - 1
        if decision >= 0 and self.episode[decision] == episode:
            self.reward[decision] = self.judge(decision)
            self.choices.append(decision)

    def judge(self, i):
        after, residual = self.human[i + 2:i + 2 + LOOKAHEAD], self.action[i + 1]
        steering = opposed = 0.0
        for part, moving in ((slice(0, 3), MOVING[0] / MAX_STEP[0]), (slice(3, 6), MOVING[1] / MAX_STEP[3])):
            steering = max(steering, float(np.linalg.norm(after[0, part]) > moving))
            motion = after[:, part].mean(0)
            size = np.linalg.norm(motion)
            if size > moving:
                opposed = max(opposed, -residual[part] @ motion / size)
        return -(steering + OPPOSITION_WEIGHT * opposed + TRIGGER_COST * after[0, 6]
                 + self.move_cost * self.requested[i + 1])

    def sample(self, random):
        oldest = np.zeros(BATCH, int)
        if self.recent:
            oldest[::2] = max(0, len(self.choices) - RECENT)
        i = np.array(self.choices)[random.integers(oldest, len(self.choices))]
        wanted = np.mean([self.wanted[i + 1 + k] for k in range(IMITATE_AHEAD)], axis=0)
        wanted[:, 6] = self.wanted[i + IMITATE_AHEAD, 6]
        scale = (1 - GAMMA) * RETURN_RANGE / (1 + OPPOSITION_WEIGHT)
        batch = {"observation": self.observation[i], "next_observation": self.observation[i + 1],
                 "human": self.human[i + 1], "next_human": self.human[i + 2],
                 "action": self.action[i + 1], "wanted": wanted, "reward": scale * self.reward[i]}
        return {name: torch.from_numpy(np.asarray(value, np.float32)) for name, value in batch.items()}


@torch.no_grad()
def decide(agent, observation):
    action = agent.actor(torch.from_numpy(observation)[None])[0].numpy().astype(float)
    return action[:6] * MAX_STEP, action[6]


def evaluate(agent, settings, trust, steps=1800, filmed=300):
    """Two minutes without noise, always with the same objects and the human's present trust."""
    world, observer = World(settings["max_offset"], 1000, trust), Observer(settings)
    steering = path = turn = pulls = 0.0
    offsets, film, observation = [], [], observer.vector(world)
    for count in range(steps):
        if count and count % EPISODE_STEPS == 0:
            world.reset()
            observer.clear()
            observation = observer.vector(world)
        result = world.step(*decide(agent, observation))
        observer.add(result)
        observation = observer.vector(world)
        moved, turned = np.linalg.norm(result["human"][:3]), np.linalg.norm(result["human"][3:])
        acting = bool(moved > MOVING[0] or turned > MOVING[1] or result["pull"])
        steering, pulls = steering + acting, pulls + result["pull"]
        path, turn = path + moved * (moved > MOVING[0]), turn + turned * (turned > MOVING[1])
        offsets.append(np.linalg.norm(world.offset))
        if count < filmed:
            film.append({"hand": world.position.copy(), "matrix": world.matrix.copy(), "gello": world.gello[0].copy(),
                         "cup": world.cup.copy(), "grasp": world.grasp.copy(), "plate": world.plate.copy(),
                         "closed": world.closed, "human": acting, "done": world.done})
    done = max(world.done, 1)
    return {"cups_per_minute": world.done * 900 / steps, "steering_share": steering / steps,
            "steering_s": steering / 15 / done, "path_cm": path * 100 / done, "turn_deg": np.degrees(turn) / done,
            "pulls": pulls / done, "trust": float(world.human.trust),
            "offset_cm": float(np.median(offsets)) * 100}, film


def train(settings, steps, eval_every, seed, report=print):
    """Returns the agent, and per `eval_every` steps one evaluation and one film."""
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    random = np.random.default_rng(seed)
    world, observer, noise = World(settings["max_offset"], seed), Observer(settings), Noise(random, settings["noise_mm"])
    agent = Agent(observer.size, settings["imitation"], settings["rl"], observer.human_slice,
                  settings["human_input"] == "masked")
    memory = Memory(observer.size, steps + 1, settings)
    curve, films, episode, observation = [], [], 0, observer.vector(world)
    for count in range(steps + 1):
        if count % eval_every == 0:
            result, film = evaluate(agent, settings, world.human.trust)
            row = {"step": count, **result}
            curve.append(row)
            films.append(film)
            report(row)
        if count and count % EPISODE_STEPS == 0:
            world.reset()
            observer.clear()
            episode += 1
            observation = observer.vector(world)
        residual, gripper = decide(agent, observation)
        wiggle = noise.step()
        requested = residual + wiggle
        result = world.step(requested, gripper)
        observer.add(result)
        observation = observer.vector(world)
        memory.add(observation, result, requested, wiggle, episode)
        while len(memory.choices) > WARMUP and agent.updates < settings["updates"] * (len(memory.choices) - WARMUP):
            agent.update(memory.sample(random), train_actor=agent.updates >= CRITIC_ONLY)
    return agent, curve, films
