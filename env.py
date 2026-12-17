import numpy as np

SIZE = 64  # frame is SIZE x SIZE grayscale
AGENT_SIZE = 6
BALL_SIZE = 4
AGENT_SPEED = 3
EPISODE_LEN = 200  # steps per episode, so EPISODE_LEN + 1 frames

NUM_ACTIONS = 5  # noop, up, down, left, right
ACTION_DELTAS = np.array([[0, 0], [0, -1], [0, 1], [-1, 0], [1, 0]]) * AGENT_SPEED

AGENT_COLOR = 255
BALL_COLOR = 128


class BallEnv:
    # A controllable square and a ball that bounces off the walls and off the square.
    # The ball's velocity is not visible in a single frame, so a world model needs at
    # least two frames of context, which is the same problem a real game has.
    def __init__(self, seed: int | None = None):
        self.rng = np.random.default_rng(seed)

        self.agent_pos = np.zeros(2)
        self.ball_pos = np.zeros(2)
        self.ball_vel = np.zeros(2)

        self.t = 0

    def reset(self) -> np.ndarray:
        self.agent_pos = self.rng.uniform(0, SIZE - AGENT_SIZE, size=2)
        self.ball_pos = self.rng.uniform(0, SIZE - BALL_SIZE, size=2)
        self.ball_vel = self.rng.uniform(1.0, 2.5, size=2) * self.rng.choice([-1, 1], size=2)
        self.t = 0
        return self.render()

    def step(self, action: int) -> tuple[np.ndarray, bool]:
        self.agent_pos = np.clip(self.agent_pos + ACTION_DELTAS[action], 0, SIZE - AGENT_SIZE)

        self.ball_pos = self.ball_pos + self.ball_vel
        for i in range(2):
            if (self.ball_pos[i] < 0 or self.ball_pos[i] > SIZE - BALL_SIZE):
                self.ball_vel[i] *= -1
                self.ball_pos[i] = np.clip(self.ball_pos[i], 0, SIZE - BALL_SIZE)

        if (self._ball_hits_agent()):
            # Reflect along the axis of least overlap, then push the ball out so it
            # doesn't stay inside the agent and flip every step.
            centre_diff = (self.ball_pos + BALL_SIZE / 2) - (self.agent_pos + AGENT_SIZE / 2)
            overlap = (BALL_SIZE + AGENT_SIZE) / 2 - np.abs(centre_diff)
            axis = int(np.argmin(overlap))
            self.ball_vel[axis] = abs(self.ball_vel[axis]) * np.sign(centre_diff[axis] or 1)
            self.ball_pos[axis] += np.sign(centre_diff[axis] or 1) * overlap[axis]
            self.ball_pos = np.clip(self.ball_pos, 0, SIZE - BALL_SIZE)

        self.t += 1
        return self.render(), self.t >= EPISODE_LEN

    def _ball_hits_agent(self) -> bool:
        lo = np.maximum(self.ball_pos, self.agent_pos)
        hi = np.minimum(self.ball_pos + BALL_SIZE, self.agent_pos + AGENT_SIZE)
        return bool(np.all(hi > lo))

    def render(self) -> np.ndarray:
        frame = np.zeros((SIZE, SIZE), dtype=np.uint8)
        ax, ay = self.agent_pos.astype(int)
        bx, by = self.ball_pos.astype(int)
        frame[ay:ay + AGENT_SIZE, ax:ax + AGENT_SIZE] = AGENT_COLOR
        frame[by:by + BALL_SIZE, bx:bx + BALL_SIZE] = BALL_COLOR
        return frame


class StickyRandomPolicy:
    # Repeating the previous action makes the agent travel across the screen instead
    # of jittering in place, which gives the world model far better state coverage.
    def __init__(self, repeat_prob: float = 0.8, seed: int | None = None):
        self.rng = np.random.default_rng(seed)
        self.repeat_prob = repeat_prob
        self.prev_action = 0

    def act(self, frame: np.ndarray) -> int:
        if (self.rng.random() > self.repeat_prob):
            self.prev_action = int(self.rng.integers(NUM_ACTIONS))
        return self.prev_action


def rollout(env: BallEnv, policy: StickyRandomPolicy) -> tuple[np.ndarray, np.ndarray]:
    frames = [env.reset()]
    actions = []
    done = False
    while not done:
        action = policy.act(frames[-1])
        frame, done = env.step(action)
        frames.append(frame)
        actions.append(action)
    # frames shape: (EPISODE_LEN + 1, SIZE, SIZE), actions shape: (EPISODE_LEN,)
    return np.stack(frames), np.array(actions, dtype=np.int64)
