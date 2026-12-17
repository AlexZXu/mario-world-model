import numpy as np

FRAME_SIZE = 64  # frames are FRAME_SIZE x FRAME_SIZE grayscale
AGENT_SIZE = 6
BALL_SIZE = 4
AGENT_SPEED = 3  # pixels moved per step
EPISODE_LENGTH = 200  # steps per episode, so an episode has EPISODE_LENGTH + 1 frames

# Each action is an (x, y) movement for the agent.
NOOP, UP, DOWN, LEFT, RIGHT = 0, 1, 2, 3, 4
NUM_ACTIONS = 5
ACTION_MOVEMENTS = np.array([
    [0, 0],    # noop
    [0, -1],   # up
    [0, 1],    # down
    [-1, 0],   # left
    [1, 0],    # right
]) * AGENT_SPEED

AGENT_COLOR = 255
BALL_COLOR = 128


class BallEnv:
    # A controllable square and a ball that bounces off the walls and off the square.
    # The ball's velocity is not visible in a single frame, so a world model needs at
    # least two frames of context, which is the same problem a real game has.
    def __init__(self, seed: int | None = None):
        self.random_generator = np.random.default_rng(seed)

        # positions are the (x, y) of the top-left corner
        self.agent_position = np.zeros(2)
        self.ball_position = np.zeros(2)
        self.ball_velocity = np.zeros(2)

        self.steps_taken = 0

    def reset(self) -> np.ndarray:
        self.agent_position = self.random_generator.uniform(0, FRAME_SIZE - AGENT_SIZE, size=2)
        self.ball_position = self.random_generator.uniform(0, FRAME_SIZE - BALL_SIZE, size=2)

        ball_speed = self.random_generator.uniform(1.0, 2.5, size=2)
        ball_direction = self.random_generator.choice([-1, 1], size=2)
        self.ball_velocity = ball_speed * ball_direction

        self.steps_taken = 0
        return self.render()

    def step(self, action: int) -> tuple[np.ndarray, bool]:
        self._move_agent(action)
        self._move_ball()

        self.steps_taken += 1
        episode_done = self.steps_taken >= EPISODE_LENGTH
        return self.render(), episode_done

    def _move_agent(self, action: int):
        new_position = self.agent_position + ACTION_MOVEMENTS[action]
        self.agent_position = np.clip(new_position, 0, FRAME_SIZE - AGENT_SIZE)

    def _move_ball(self):
        self.ball_position = self.ball_position + self.ball_velocity

        max_ball_position = FRAME_SIZE - BALL_SIZE
        for axis in [0, 1]:  # x, then y
            hit_wall = self.ball_position[axis] < 0 or self.ball_position[axis] > max_ball_position
            if (hit_wall):
                self.ball_velocity[axis] *= -1
                self.ball_position[axis] = np.clip(self.ball_position[axis], 0, max_ball_position)

        if (self._ball_overlaps_agent()):
            self._bounce_ball_off_agent()

    def _bounce_ball_off_agent(self):
        # Reflect along the axis where the two boxes overlap the least (that's the side
        # the ball came in from), then push the ball out so it doesn't stay inside the
        # agent and flip direction every step.
        ball_center = self.ball_position + BALL_SIZE / 2
        agent_center = self.agent_position + AGENT_SIZE / 2
        center_offset = ball_center - agent_center
        overlap = (BALL_SIZE + AGENT_SIZE) / 2 - np.abs(center_offset)

        axis = int(np.argmin(overlap))
        # which way the ball should go: away from the agent's center
        away_from_agent = 1 if (center_offset[axis] >= 0) else -1

        self.ball_velocity[axis] = abs(self.ball_velocity[axis]) * away_from_agent
        self.ball_position[axis] += overlap[axis] * away_from_agent
        self.ball_position = np.clip(self.ball_position, 0, FRAME_SIZE - BALL_SIZE)

    def _ball_overlaps_agent(self) -> bool:
        # Two boxes overlap when the intersection of their ranges is non-empty on both axes.
        intersection_start = np.maximum(self.ball_position, self.agent_position)
        intersection_end = np.minimum(self.ball_position + BALL_SIZE, self.agent_position + AGENT_SIZE)
        return bool(np.all(intersection_end > intersection_start))

    def render(self) -> np.ndarray:
        frame = np.zeros((FRAME_SIZE, FRAME_SIZE), dtype=np.uint8)

        agent_x, agent_y = self.agent_position.astype(int)
        ball_x, ball_y = self.ball_position.astype(int)

        # numpy images are indexed [row, column], i.e. [y, x]
        frame[agent_y:agent_y + AGENT_SIZE, agent_x:agent_x + AGENT_SIZE] = AGENT_COLOR
        frame[ball_y:ball_y + BALL_SIZE, ball_x:ball_x + BALL_SIZE] = BALL_COLOR
        return frame


class StickyRandomPolicy:
    # Repeating the previous action makes the agent travel across the screen instead
    # of jittering in place, which gives the world model far better state coverage.
    def __init__(self, repeat_probability: float = 0.8, seed: int | None = None):
        self.random_generator = np.random.default_rng(seed)
        self.repeat_probability = repeat_probability
        self.previous_action = NOOP

    def act(self, frame: np.ndarray) -> int:
        should_pick_new_action = self.random_generator.random() > self.repeat_probability
        if (should_pick_new_action):
            self.previous_action = int(self.random_generator.integers(NUM_ACTIONS))
        return self.previous_action


def rollout(env: BallEnv, policy: StickyRandomPolicy) -> tuple[np.ndarray, np.ndarray]:
    # actions[t] is the action taken in frames[t], which produced frames[t + 1]
    frames = [env.reset()]
    actions = []

    episode_done = False
    while not episode_done:
        action = policy.act(frames[-1])
        next_frame, episode_done = env.step(action)
        frames.append(next_frame)
        actions.append(action)

    # frames shape: (EPISODE_LENGTH + 1, FRAME_SIZE, FRAME_SIZE), actions shape: (EPISODE_LENGTH,)
    return np.stack(frames), np.array(actions, dtype=np.int64)
