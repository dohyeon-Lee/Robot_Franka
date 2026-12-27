"""Online learning while the scripted human steers. The actor is kept every `save_every` steps.

Reward, as on the robot:  r = -(human moved or pulled the trigger) - 0.5 * opposition
"""
import numpy as np
import torch

from agent import GAMMA, RETURN_RANGE, Agent, decide
from observation import Observer
from world import EPISODE_STEPS, MAX_STEP, World, limit

LOOKAHEAD = 5                 # Steps of human motion compared with the residual
IMITATE_AHEAD = 3             # The motion that follows an observation, averaged
UNDO_STEPS = 30               # A gripper change the human reverts within 2 s was wrong
OPPOSITION_WEIGHT = 0.5
MOVING = (0.0015, np.radians(0.5))    # Human motion per step that counts as steering
WARMUP, CRITIC_ONLY, BATCH = 1000, 500, 256
UPDATES_PER_STEP = {"imitation": 2, "rl": 4}    # As on the robot: 2 actor updates per step either way


def steered(result):
    """Did the human move the arm or pull the trigger in this step?"""
    human = result["human"]
    return bool(np.linalg.norm(human[:3]) > MOVING[0] or np.linalg.norm(human[3:]) > MOVING[1]
                or result["pull"])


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

    def __init__(self, capacity):
        self.count, self.choices = 0, []
        self.observation = np.zeros((capacity, Observer.size), np.float32)
        self.human, self.action, self.wanted = np.zeros((3, capacity, 7), np.float32)
        self.episode, self.reward = np.zeros((2, capacity), np.float32)
        self.policy_change = None     # Row in which the policy last changed the gripper

    def add(self, observation, result, noise, episode):
        i = self.count
        self.observation[i] = observation
        self.human[i] = np.append(result["human"] / MAX_STEP, result["pull"])
        self.action[i] = np.append(result["residual"] / MAX_STEP, result["closed"])
        # What really happened, human and residual together, is what the policy should do by itself.
        # The exploration noise in it was nobody's intention.
        self.wanted[i] = np.append((result["total"] - noise) / MAX_STEP, result["closed"])
        self.episode[i] = episode
        if result["changed_by"] == "policy":
            self.policy_change = i
        elif result["changed_by"] == "human":
            # What the human undid at once was never right: imitate the corrected gripper instead.
            # A later change (letting go of a cup that was held well) says nothing about the policy.
            if (self.policy_change is not None and self.episode[self.policy_change] == episode
                    and i - self.policy_change <= UNDO_STEPS):
                self.wanted[self.policy_change:i, 6] = result["closed"]
            self.policy_change = None
        self.count += 1
        decision = i - LOOKAHEAD - 1
        if decision >= 0 and self.episode[decision] == episode:
            self.reward[decision] = self.judge(decision)
            self.choices.append(decision)

    def judge(self, i):
        after, residual = self.human[i + 2:i + 2 + LOOKAHEAD], self.action[i + 1]
        moved, opposed = float(after[0, 6] > 0), 0.0
        for part, moving in ((slice(0, 3), MOVING[0] / MAX_STEP[0]), (slice(3, 6), MOVING[1] / MAX_STEP[3])):
            moved = max(moved, float(np.linalg.norm(after[0, part]) > moving))
            motion = after[:, part].mean(0)
            size = np.linalg.norm(motion)
            if size > moving:
                opposed = max(opposed, -residual[part] @ motion / size)
        return -(moved + OPPOSITION_WEIGHT * opposed)

    def sample(self, random):
        i = np.array(self.choices)[random.integers(len(self.choices), size=BATCH)]
        wanted = np.mean([self.wanted[i + 1 + k] for k in range(IMITATE_AHEAD)], axis=0)
        wanted[:, 6] = self.wanted[i + IMITATE_AHEAD, 6]
        scale = (1 - GAMMA) * RETURN_RANGE / (1 + OPPOSITION_WEIGHT)
        batch = {"observation": self.observation[i], "next_observation": self.observation[i + 1],
                 "human": self.human[i + 1], "next_human": self.human[i + 2],
                 "action": self.action[i + 1], "wanted": wanted, "reward": scale * self.reward[i]}
        return {name: torch.from_numpy(np.asarray(value, np.float32)) for name, value in batch.items()}


def train(settings, steps, save_every, seed, report=print):
    """Returns the saved actors: [{"step", "trust", "actor"}], the first one before any learning."""
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    random = np.random.default_rng(seed)
    world, noise = World(seed), Noise(random, settings["noise_mm"])
    observer = Observer(world)
    agent = Agent(Observer.size, settings["imitation"], settings["rl"])
    memory = Memory(steps + 1)
    saved, episode, steering = [], 0, 0
    updates_per_step = UPDATES_PER_STEP["rl" if settings["rl"] else "imitation"]
    observation = observer.vector(world)
    for count in range(steps + 1):
        if count % save_every == 0:
            actor = {name: value.clone() for name, value in agent.actor.state_dict().items()}
            saved.append({"step": count, "trust": float(world.human.trust), "actor": actor})
            if count:
                report(count, steering / save_every, world.human.trust)
            steering = 0
        if count and count % EPISODE_STEPS == 0:
            world.reset()
            observer.clear(world)
            episode += 1
            observation = observer.vector(world)
        residual, gripper = decide(agent.actor, observation)
        wiggle = noise.step()
        result = world.step(residual + wiggle, gripper)
        steering += steered(result)
        observer.add(world)
        observation = observer.vector(world)
        memory.add(observation, result, wiggle, episode)
        while len(memory.choices) > WARMUP and agent.updates < updates_per_step * (len(memory.choices) - WARMUP):
            # With RL the critic learns alone first, so the actor does not follow an untrained critic.
            agent.update(memory.sample(random), train_actor=not settings["rl"] or agent.updates >= CRITIC_ONLY)
    return saved
