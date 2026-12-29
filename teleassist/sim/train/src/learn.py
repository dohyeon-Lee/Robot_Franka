"""Online learning while the scripted human steers. The actor is kept every `save_every` steps.

Asynchronous, after Live Imitation (arXiv 2612.16126). Two processes run side by side:
    control loop  drives at 15 Hz in real time, sends every step to the learner and takes the newest
                  weights before every decision, also in the middle of an episode
    learner       trains without pause on all steps so far and publishes after every few updates
How many updates one step gets therefore depends on the speed of the machine.

Reward, as on the robot:  r = -(human moved or pulled the trigger) - 0.5 * opposition
"""
from queue import Empty
import time

import numpy as np
import torch
from torch.multiprocessing import get_context
from torch.nn.utils import parameters_to_vector, vector_to_parameters

from agent import GAMMA, HORIZON, RETURN_RANGE, Agent, Driver, make_actor
from observation import Observer, observation_size
from world import EPISODE_STEPS, MAX_STEP, World, limit

LOOKAHEAD = 5                 # Steps of human motion compared with the residual
IMITATE_AHEAD = 3             # Steps averaged into one target, see Memory.wanted_after
UNDO_STEPS = 30               # A gripper change the human reverts within 2 s was wrong
OPPOSITION_WEIGHT = 0.5
MOVING = (0.0015, np.radians(0.5))    # Human motion per step that counts as steering
WARMUP, CRITIC_ONLY, BATCH = 1000, 500, 256
STEP_S = 1 / 15
UPDATES_PER_PUBLISH = 5       # As in the paper
LEARNER_THREADS = 2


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

    def __init__(self, capacity, size, chunk=False, average=IMITATE_AHEAD, correction=None, blend=False,
                 present_first=False, batch=BATCH):
        self.batch = batch
        self.average = average        # Steps averaged into each target
        self.correction = correction  # First and last step after an action in which the human corrects it
        self.blend = blend            # Look that far ahead only as far as the residual does the moving
        self.present_first = present_first    # Learn the first WARMUP steps as a plain demonstration
        self.targets = np.arange(1, HORIZON + 1) if chunk else np.array([1])    # First step of each
        # Rows that must follow an observation before it can be learned from
        self.rows_after = max(LOOKAHEAD + 1, self.targets[-1] + average - 1,
                              self.targets[-1] + (correction[1] if correction else 0))
        self.count = self.ready = 0
        self.choices = np.zeros(capacity, int)    # The first `ready` are transitions to learn from
        self.observation = np.zeros((capacity, size), np.float32)
        self.human, self.action, self.wanted = np.zeros((3, capacity, 7), np.float32)
        self.residual = np.zeros((capacity, 6), np.float32)    # Without the exploration noise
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
        self.residual[i] = (result["residual"] - noise) / MAX_STEP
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
        decision = i - self.rows_after
        if decision >= 0 and self.episode[decision] == episode:
            self.reward[decision] = self.judge(decision)
            self.choices[self.ready] = decision
            self.ready += 1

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

    def wanted_after(self, i):
        """For each target the mean motion of `average` steps from there, and the gripper after them.

        The very next step alone is nearly the last action, which the policy sees: it would learn
        to go on moving instead of looking at the cup.

        With `correction`: the residual of that step plus what the human did about it. The human sees a
        residual only after the delay of the robot and reacts later still, so the mean human motion of
        the steps `correction` after it belongs to it. When the human leaves it alone it was right.

        With `blend`: without a residual there is nothing to correct, so the human motion is a plan and
        belongs to its own time. The larger the residual's share of the motion, the later the human
        motion that is taken.
        With `present_first`: in the first WARMUP steps, where the human drives alone, the motion itself.
        """
        rows = i[:, None] + self.targets if len(self.targets) > 1 else i + 1
        wanted = np.mean([self.wanted[rows + k] for k in range(self.average)], axis=0)
        if self.correction:
            first, last = self.correction
            residual = self.residual[rows]
            human = np.mean([self.human[rows + k, :6] for k in range(first, last + 1)], axis=0)
            if self.blend:
                now = np.mean([self.human[rows + k, :6] for k in range(self.average)], axis=0)
                for part in (slice(0, 3), slice(3, 6)):
                    own, others = (np.linalg.norm(x[..., part], axis=-1, keepdims=True) for x in (residual, now))
                    share = own / (own + others + 1e-6)
                    human[..., part] = (1 - share) * now[..., part] + share * human[..., part]
            wanted[..., :6] = residual + human
            if self.present_first:
                alone = i < WARMUP
                wanted[alone, ..., :6] = self.wanted[rows[alone], :6]
        wanted[..., 6] = self.wanted[rows + self.average - 1, 6]
        return wanted

    def sample(self, random):
        first, last = 0, self.ready
        if self.present_first:        # The demonstration, until there are as many steps with the policy
            alone = np.searchsorted(self.choices[:self.ready], WARMUP)
            first, last = (alone, self.ready) if self.ready - alone >= WARMUP else (0, alone)
        i = self.choices[random.integers(first, last, size=self.batch)]
        wanted = self.wanted_after(i)
        scale = (1 - GAMMA) * RETURN_RANGE / (1 + OPPOSITION_WEIGHT)
        batch = {"observation": self.observation[i], "next_observation": self.observation[i + 1],
                 "human": self.human[i + 1], "next_human": self.human[i + 2],
                 "action": self.action[i + 1], "wanted": wanted, "reward": scale * self.reward[i]}
        return {name: torch.from_numpy(np.asarray(value, np.float32)) for name, value in batch.items()}


class Policy:
    """The newest actor weights, in memory shared by the control loop and the learner."""

    def __init__(self, context, actor):
        self.lock = context.Lock()
        self.weights = parameters_to_vector(actor.parameters()).detach().clone().share_memory_()
        self.updates = torch.zeros((), dtype=torch.int64).share_memory_()
        self.time = torch.zeros((), dtype=torch.float64).share_memory_()    # When they were published

    def publish(self, agent):
        weights = parameters_to_vector(agent.actor.parameters()).detach()
        with self.lock:
            self.weights.copy_(weights)
            self.updates.fill_(agent.updates)
            self.time.fill_(time.monotonic())

    def load(self, actor):
        """Returns how many updates the weights have had and how old they are (s)."""
        with self.lock:
            vector_to_parameters(self.weights.clone(), actor.parameters())
            return int(self.updates), time.monotonic() - float(self.time)


def learn(settings, capacity, seed, steps, policy, ready):
    """The learner process: never waits for the control loop, which never waits for it."""
    torch.manual_seed(seed)
    torch.set_num_threads(LEARNER_THREADS * (3 if settings["diffusion"] else 1))
    random = np.random.default_rng(seed)
    size = observation_size(settings["history"], settings["state_history"])
    agent = Agent(size, settings["imitation"], settings["rl"], settings["chunk"], settings["diffusion"])
    memory = Memory(capacity, size, settings["chunk"] or settings["diffusion"], settings["average"],
                    settings["correction"], settings["blend"], settings["present_first"], settings["batch"])
    rate, due = settings["updates_per_s"], 0.0
    ready.set()
    while True:
        try:
            while True:
                memory.add(*steps.get(block=memory.ready <= settings["start_after"]))
        except Empty:
            pass
        if rate:                      # As on the robot: publish each update, never catch up
            time.sleep(max(0.0, due - time.monotonic()))
            due = time.monotonic() + 1 / rate
        for _ in range(1 if rate else UPDATES_PER_PUBLISH):
            # With RL the critic learns alone first, so the actor does not follow an untrained critic.
            agent.update(memory.sample(random), train_actor=not settings["rl"] or agent.updates >= CRITIC_ONLY)
        policy.publish(agent)


def train(settings, steps, save_every, seed, report=print):
    """The control loop, in real time. Returns the saved actors: [{"step", "trust", "updates", "actor"}],
    the first one before any learning."""
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    random = np.random.default_rng(seed)
    world, noise = World(seed, human=settings["human"]), Noise(random, settings["noise_mm"])
    observer = Observer(world, settings["history"], settings["state_history"])
    actor = make_actor(observation_size(settings["history"], settings["state_history"]), settings["chunk"],
                       settings["diffusion"])
    driver = Driver(actor, settings["chunk"], settings["execute"])
    if settings["diffusion"]:
        torch.set_num_threads(2)            # Sampling at every step would not fit into 1/15 s with one

    context = get_context("spawn")
    queue, policy, ready = context.Queue(), Policy(context, actor), context.Event()
    learner = context.Process(target=learn, args=(settings, steps + 1, seed, queue, policy, ready), daemon=True)
    learner.start()
    try:
        while not ready.wait(1):                # Starting a process takes a while; drive only then
            if not learner.is_alive():
                raise RuntimeError("the learner process did not start")
        saved, episode, steering, ages, late = [], 0, 0, [], 0
        observation = observer.vector(world)
        due = time.monotonic()
        for count in range(steps + 1):
            updates, age = policy.load(actor)
            driver.updates = updates
            if updates:
                ages.append(age)
            if count % save_every == 0:
                weights = {name: value.clone() for name, value in actor.state_dict().items()}
                saved.append({"step": count, "trust": float(world.human.trust), "updates": updates, "actor": weights})
                if count:
                    report(count, steering / save_every, world.human.trust, updates,
                           np.median(ages) if ages else None, late / save_every)
                steering, ages, late = 0, [], 0
                if not learner.is_alive():
                    raise RuntimeError("the learner process stopped")
            if count and count % EPISODE_STEPS == 0:
                world.reset()
                observer.clear(world)
                driver.reset()
                episode += 1
                observation = observer.vector(world)
            residual, gripper = driver.decide(observation)
            wiggle = noise.step()
            result = world.step(residual + wiggle, gripper)
            steering += steered(result)
            observer.add(world, result)
            observation = observer.vector(world)
            queue.put((observation, result, wiggle, episode))

            due += STEP_S
            left = due - time.monotonic()
            if left > 0:
                time.sleep(left)
            else:                               # Go on from now instead of rushing to catch up
                late, due = late + 1, time.monotonic()
        return saved
    finally:
        queue.cancel_join_thread()
        learner.terminate()
        learner.join()
