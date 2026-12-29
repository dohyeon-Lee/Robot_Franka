"""A cup, a plate, a delayed robot hand and a scripted human. 15 steps per second, SI units.

The robot target is the GELLO pose plus the accumulated residual:
    position = gello_position + offset        rotation = gello_rotation @ offset_rotation
so a human motion keeps its direction however large the residual has become.
"""
from collections import deque

import numpy as np

MAX_STEP = np.array([0.005] * 3 + [np.radians(2)] * 3)    # Residual per step: 5 mm and 2 degrees
BOX = np.array([[-0.35, -0.35, 0.01], [0.35, 0.35, 0.35]])
HOME = np.array([0.0, 0.0, 0.2])
GRASP_HEIGHT, PLACE_HEIGHT, CARRY_HEIGHT = 0.03, 0.05, 0.12
GRASP_ERROR = (0.012, np.radians(12))
ROBOT_DELAY = 2
REACTION = (2, 5)              # Steps; the human's reaction time wanders between these
EPISODE_STEPS = 600           # Then record is pressed and everything restarts at HOME
FEATURE_SIZE = 128


def rotation(vector):
    """Rotation vector -> matrix"""
    angle = np.linalg.norm(vector)
    if angle < 1e-9:
        return np.eye(3)
    x, y, z = vector / angle
    cross = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + np.sin(angle) * cross + (1 - np.cos(angle)) * cross @ cross


def rotation_vector(matrix):
    angle = np.arccos(np.clip((np.trace(matrix) - 1) / 2, -1, 1))
    axis = np.array([matrix[2, 1] - matrix[1, 2], matrix[0, 2] - matrix[2, 0], matrix[1, 0] - matrix[0, 1]])
    return axis / 2 if angle < 1e-6 else axis * angle / (2 * np.sin(angle))


def limit(vector, size):
    norm = np.linalg.norm(vector)
    return vector if norm <= size else vector * (size / norm)


class Human:
    """Steers only what the residual does not do already, and waits longer the better it does.

    Everything about the motion is seen late: where the hand was a reaction time ago, and how much
    of its motion came from the residual then, after the delay of the robot.

    subtracts (0 to 1): the share of the residual's motion that the human takes off the own motion.
    anticipates: the human knows the own motion at once and adds what is not visible yet to the hand
    that is seen, so a planned motion slows down in time. Only the residual still comes as a surprise.

    trust (0 to 1): of the recent half minute in which something had to be done, how often the
    residual was already doing it. Below one half the human helps at once; above it the human
    starts to wait. There is no schedule, and trust falls again when the policy gets worse.
    """

    LONGEST_WAIT = 30             # Steps (2 s) of visible error before a trusting human helps
    TRUST_STEPS = 450

    def __init__(self, random, trust=0.0, subtracts=1.0, anticipates=False):
        self.random, self.trust = random, trust
        self.subtracts, self.anticipates = subtracts, anticipates
        self.reset()

    def reset(self):
        self.wrong = np.zeros(3)  # Steps of visible error: position, rotation, gripper
        self.rest = 0
        self.reaction = self.next_reaction = self.random.integers(REACTION[0], REACTION[1] + 1)

    def react(self):
        """The present reaction time (steps). About once a second it drifts to another one."""
        if self.random.random() < 1 / 15:
            self.next_reaction = self.random.integers(REACTION[0], REACTION[1] + 1)
        self.reaction += np.sign(self.next_reaction - self.reaction)
        return self.reaction

    def act(self, world):
        """Base-frame motion (6) and whether the trigger is pulled."""
        patience = 1 + max(0, 2 * self.trust - 1) * (self.LONGEST_WAIT - 1)
        position, matrix, done_by_residual, shown, shown_matrix = world.seen[-1 - self.react()]
        done_by_residual = self.subtracts * done_by_residual
        hand, hand_matrix = position, matrix
        if self.anticipates:
            hand = position + world.gello[0] - shown
            hand_matrix = world.gello[1] @ shown_matrix.T @ matrix
        goal_position, goal_matrix = world.goal(hand)
        error = np.concatenate([goal_position - hand, rotation_vector(goal_matrix @ hand_matrix.T)])
        motion, needed = np.zeros(6), False
        for index, (speed, smallest) in enumerate(((0.006, 0.002), (np.radians(2.5), np.radians(0.7)))):
            part = slice(3 * index, 3 * index + 3)
            wanted = limit(0.2 * error[part], speed)
            missing = wanted - done_by_residual[part]
            needed = needed or np.linalg.norm(wanted) > smallest
            is_wrong = np.linalg.norm(missing) > max(smallest, 0.5 * np.linalg.norm(wanted))
            self.wrong[index] = self.wrong[index] + 1 if is_wrong else 0
            if self.wrong[index] >= patience:
                motion[part] = missing
        motion += self.random.normal(0, 1, 6) * ([0.0002] * 3 + [np.radians(0.05)] * 3)

        self.rest = max(0, self.rest - 1)
        self.wrong[2] = self.wrong[2] + 1 if world.closed != world.should_close(position, matrix) else 0
        if needed or self.wrong[2]:
            self.trust += (float(not self.wrong.any()) - self.trust) / self.TRUST_STEPS
        pull = self.wrong[2] >= 6 + patience and self.rest == 0
        if pull:
            self.rest, self.wrong[2] = 12, 0
        return motion, pull


class Planner:
    """Stands in for a VLA above the residual, for evaluation only.

    Every `every` steps it gives the right motion towards the goal for one step and asks for the
    right gripper, whatever the residual is doing; in between it gives nothing. every 0: never.
    """

    def __init__(self, every):
        self.every, self.trust = every, 1.0

    def reset(self):
        pass

    def act(self, world):
        if not self.every or world.count % self.every:
            return np.zeros(6), False
        position, matrix = world.position, world.matrix
        goal_position, goal_matrix = world.goal(position)
        motion = np.concatenate([limit(0.2 * (goal_position - position), 0.006),
                                 limit(0.2 * rotation_vector(goal_matrix @ matrix.T), np.radians(2.5))])
        return motion, world.closed != world.should_close(position, matrix)


class World:
    def __init__(self, seed=0, trust=0.0, every=None, human=None):
        """human: how the scripted human differs from the usual one, see Human.
        every: None for the scripted human, or n for a Planner every n steps (0: no planner)."""
        self.random = np.random.default_rng(seed)
        self.human = Human(self.random, trust, **(human or {})) if every is None else Planner(every)
        self.projection = np.random.default_rng(123).normal(size=(FEATURE_SIZE, 11)) * 0.7    # The "camera"
        self.done = 0
        self.reset()

    # --- Objects ---

    def new_objects(self):
        while True:
            cup, plate = self.random.uniform(-0.2, 0.2, (2, 2))
            if np.linalg.norm(cup - plate) > 0.15:
                break
        self.cup = np.append(cup, GRASP_HEIGHT)
        self.plate = np.append(plate, 0.0)
        self.grasp = rotation(self.random.uniform(-1, 1, 3) * np.radians([15, 15, 40]))
        self.held = False

    def goal(self, position):
        """Where the hand should go now: above the target first, then down."""
        target = self.plate + [0, 0, PLACE_HEIGHT] if self.held else self.cup
        away = np.linalg.norm((target - position)[:2]) > 0.03
        return target + [0, 0, CARRY_HEIGHT - target[2]] * np.array(away), self.grasp

    def grasp_error(self, position, matrix):
        return np.linalg.norm(self.cup - position), np.linalg.norm(rotation_vector(self.grasp @ matrix.T))

    def over_plate(self, position):
        return np.linalg.norm((self.plate - position)[:2]) < 0.025 and position[2] < PLACE_HEIGHT + 0.02

    def should_close(self, position, matrix):
        if self.held:
            return not self.over_plate(position)
        distance, angle = self.grasp_error(position, matrix)
        return distance < 0.7 * GRASP_ERROR[0] and angle < 0.7 * GRASP_ERROR[1]

    # --- Time ---

    def reset(self):
        self.gello = [HOME.copy(), np.eye(3)]
        self.offset, self.offset_rotation = np.zeros(3), np.eye(3)
        self.position, self.matrix = HOME.copy(), np.eye(3)
        self.pending = deque([(HOME, np.eye(3))] * (ROBOT_DELAY + 1), maxlen=ROBOT_DELAY + 1)
        self.pending_residual = deque([np.zeros(6)] * (ROBOT_DELAY + 1), maxlen=ROBOT_DELAY + 1)
        self.residual_motion = np.zeros(6)    # Part of the hand's motion that the residual makes
        # The part of the human's own motion that the robot has already made
        self.pending_gello = deque([(HOME, np.eye(3))] * (ROBOT_DELAY + 1), maxlen=ROBOT_DELAY + 1)
        self.shown = (HOME.copy(), np.eye(3))
        self.seen = deque([(HOME, np.eye(3), np.zeros(6), *self.shown)] * (REACTION[1] + 1), maxlen=REACTION[1] + 1)
        self.opening, self.closed, self.human_gripper = 1.0, False, False
        self.count = 0
        self.human.reset()
        self.new_objects()

    def target(self):
        return np.clip(self.gello[0] + self.offset, *BOX), self.gello[1] @ self.offset_rotation

    def step(self, residual, gripper=0.0):
        """residual: hand frame (6). gripper: > 0.3 asks to close, < -0.3 to open."""
        before, before_matrix = self.target()
        motion, pull = self.human.act(self)
        self.gello = [self.gello[0] + motion[:3], rotation(motion[3:]) @ self.gello[1]]
        applied = self.add_residual(residual, before_matrix)
        after, after_matrix = self.target()

        # Pulling the trigger always means "the other way round". The policy may only
        # change the gripper again after it has agreed with the human once.
        changed_by = None
        wanted = self.closed if abs(gripper) < 0.3 else gripper > 0
        if pull:
            self.closed, self.human_gripper, changed_by = not self.closed, True, "human"
        elif wanted == self.closed:
            self.human_gripper = False
        elif not self.human_gripper:
            self.closed, changed_by = wanted, "policy"

        self.pending.append((after, after_matrix))
        late_position, late_matrix = self.pending[0]
        self.position = self.position + 0.5 * (late_position - self.position)
        self.matrix = rotation(0.5 * rotation_vector(late_matrix @ self.matrix.T)) @ self.matrix
        self.residual_motion = self.residual_motion + 0.5 * (self.pending_residual[0] - self.residual_motion)
        self.pending_gello.append(tuple(self.gello))
        (late_position, late_matrix), (shown, shown_matrix) = self.pending_gello[0], self.shown
        self.shown = (shown + 0.5 * (late_position - shown),
                      rotation(0.5 * rotation_vector(late_matrix @ shown_matrix.T)) @ shown_matrix)
        self.move_objects()
        self.seen.append((self.position, self.matrix, self.residual_motion, *self.shown))
        self.count += 1
        return {
            "human": np.concatenate([before_matrix.T @ motion[:3], before_matrix.T @ motion[3:]]),
            "pull": float(pull), "residual": applied,
            "total": np.concatenate([before_matrix.T @ (after - before),
                                     rotation_vector(before_matrix.T @ after_matrix)]),
            "closed": 1.0 if self.closed else -1.0, "changed_by": changed_by,
        }

    def add_residual(self, residual, matrix):
        residual = np.concatenate([limit(residual[:3], MAX_STEP[0]), limit(residual[3:], MAX_STEP[3])])
        offset, offset_rotation = self.offset, self.offset_rotation
        wanted = offset + matrix @ residual[:3]
        turned = offset_rotation @ rotation(residual[3:])
        # The residual never leaves the box; the human is not limited by it.
        hand = self.gello[0]
        low, high = np.minimum(BOX[0], hand + offset), np.maximum(BOX[1], hand + offset)
        self.offset = np.clip(hand + wanted, low, high) - hand
        self.offset_rotation = turned
        applied_base = np.concatenate([self.offset - offset, rotation_vector(
            (self.gello[1] @ turned) @ (self.gello[1] @ offset_rotation).T)])
        self.pending_residual.append(applied_base)
        return np.concatenate([matrix.T @ applied_base[:3], rotation_vector(offset_rotation.T @ turned)])

    def move_objects(self):
        self.opening = np.clip(self.opening + (-0.25 if self.closed else 0.25), 0, 1)
        if self.held:
            self.cup = self.position.copy()
            if self.opening > 0.5:
                if self.over_plate(self.position):
                    self.done += 1
                    self.new_objects()
                else:
                    self.held = False
                    self.cup = np.append(self.position[:2], GRASP_HEIGHT)
        elif self.closed and self.opening == 0.25:      # The fingers arrive at the cup
            distance, angle = self.grasp_error(self.position, self.matrix)
            self.held = distance < GRASP_ERROR[0] and angle < GRASP_ERROR[1]

    def feature(self):
        """What a wrist camera could show, mixed into an unstructured vector."""
        to_hand = self.matrix.T
        seen = np.concatenate([
            to_hand @ (self.cup - self.position) / 0.1,
            to_hand @ rotation_vector(self.grasp @ self.matrix.T) / 0.3,
            to_hand @ (self.plate - self.position) / 0.1, [float(self.held), self.opening]])
        return np.tanh(self.projection @ seen / 2) + self.random.normal(0, 0.02, FEATURE_SIZE)
