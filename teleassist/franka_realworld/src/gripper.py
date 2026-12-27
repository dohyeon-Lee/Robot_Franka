"""Open or closed, shared by the human and the policy.

Pulling the trigger always means "the other way round", whoever made the last change.
After that the policy may only change the gripper once it has agreed with the human.
"""
PULLED, RELEASED = 0.95, 0.05    # Trigger: 0 released, 1 fully pulled
SURE = 0.3                       # The policy says -1 (open) to 1 (close); in between it has no opinion
HOLD_STEPS = 3                   # It has to want the same change for this many steps
SAME_MOMENT_STEPS = 4            # A pull right after a policy change meant that same change


class Gripper:
    def __init__(self):
        self.armed = False       # Released since the last pull
        self.reset()

    def reset(self):
        self.closed = False
        self.human_decided = False
        self.wish_steps = 0
        self.since_policy = SAME_MOMENT_STEPS + 1

    def pulled(self, trigger):
        """True once for every full pull."""
        if trigger <= RELEASED:
            self.armed = True
        if trigger < PULLED or not self.armed:
            return False
        self.armed = False
        return True

    def human_toggle(self):
        """Returns whether the gripper changed."""
        self.human_decided, self.wish_steps = True, 0
        if self.since_policy <= SAME_MOMENT_STEPS:
            return False
        self.closed = not self.closed
        return True

    def policy_step(self, wish):
        """Call once per control step, with 0 without a policy. Returns whether the gripper changed."""
        self.since_policy += 1
        wants_change = abs(wish) >= SURE and (wish > 0) != self.closed
        if abs(wish) >= SURE and not wants_change:
            self.human_decided = False
        self.wish_steps = self.wish_steps + 1 if wants_change and not self.human_decided else 0
        if self.wish_steps < HOLD_STEPS:
            return False
        self.closed = not self.closed
        self.wish_steps = self.since_policy = 0
        return True
