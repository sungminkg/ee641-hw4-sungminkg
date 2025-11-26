"""
Stochastic gridworld environment for reinforcement learning.
"""

import numpy as np
from typing import Tuple, List, Optional, Dict


class GridWorldEnv:
    """
    5x5 Stochastic GridWorld Environment.

    The agent navigates a grid with stochastic transitions:
    - 0.8 probability of moving in the intended direction
    - 0.1 probability of drifting left (perpendicular)
    - 0.1 probability of drifting right (perpendicular)

    Grid layout:
    - Start: (0, 0)
    - Goal: (4, 4)
    - Obstacles: (2, 2), (1, 3)
    - Penalties: (3, 1), (0, 3)
    """

    def __init__(self, seed: Optional[int] = None):
        """
        Initialize gridworld environment.

        Args:
            seed: Random seed for reproducibility
        """
        self.grid_size = 5
        self.max_steps = 50

        # Define special cells
        self.start_pos = (0, 0)
        self.goal_pos = (4, 4)
        self.obstacles = [(1, 2), (2, 1)]
        self.penalties = [(3, 3), (3, 0)]

        # Rewards
        self.goal_reward = 10.0
        self.penalty_reward = -5.0
        self.step_cost = -0.1

        # Transition probabilities
        self.prob_intended = 0.8
        self.prob_drift = 0.1

        # Actions: 0=UP, 1=RIGHT, 2=DOWN, 3=LEFT
        self.action_space = 4
        self.action_names = ['UP', 'RIGHT', 'DOWN', 'LEFT']

        if seed is not None:
            np.random.seed(seed)

        self.reset()


    def reset(self) -> int:
        """
        Reset environment to initial state.

        Returns:
            state: Initial state index
        """
        # Initialize agent position to start position
        self.agent_pos = self.start_pos

        # Reset step counter
        self.steps = 0

        # Reset done flag
        self.done = False

        # Return initial state index
        return self._pos_to_state(self.agent_pos)


    def step(self, action: int) -> Tuple[int, float, bool, Dict]:
        """
        Execute action in environment.

        Args:
            action: Action index (0-3)

        Returns:
            next_state: Next state index
            reward: Reward received
            done: Whether episode terminated
            info: Additional information
        """

        # Already done → stay and return
        if self.done:
            return self._pos_to_state(self.agent_pos), 0.0, True, {}

        # Sample stochastic next position from transition distribution
        pos = self.agent_pos
        candidates = self._get_next_positions(pos, action)

        positions, probs = zip(*candidates)
        idx = np.random.choice(len(positions), p=probs)
        next_pos = positions[idx]

        # Compute reward
        reward = self._calculate_reward(next_pos)

        # Update environment
        self.agent_pos = next_pos
        self.steps += 1

        # Check termination conditions
        if next_pos == self.goal_pos:
            self.done = True
        elif self.steps >= self.max_steps:
            self.done = True

        next_state = self._pos_to_state(next_pos)

        return next_state, reward, self.done, {}


    def get_transition_prob(self, state: int, action: int) -> Dict[int, float]:
        """
        Get transition probabilities P(s'|s,a).

        Args:
            state: Current state index
            action: Action index

        Returns:
            Dictionary mapping next_state -> probability
        """

        # Convert state → (row, col)
        pos = self._state_to_pos(state)

        # Terminal state → self-loop transition
        if pos == self.goal_pos:
            return {state: 1.0}

        # Get all possible (next_position, probability) pairs
        candidates = self._get_next_positions(pos, action)

        # Convert next positions → state indices and merge probs
        transition_dict = {}
        for next_pos, prob in candidates:
            next_state = self._pos_to_state(next_pos)

            if next_state in transition_dict:
                transition_dict[next_state] += prob
            else:
                transition_dict[next_state] = prob

        return transition_dict


    def get_reward(self, state: int, action: int, next_state: int) -> float:
        """
        Get reward for transition.

        Args:
            state: Current state index
            action: Action taken
            next_state: Resulting state

        Returns:
            Reward value
        """
        # Convert next_state → (row, col)
        next_pos = self._state_to_pos(next_state)

        # Goal reached
        if next_pos == self.goal_pos:
            return self.goal_reward

        # Penalty cell
        if next_pos in self.penalties:
            return self.penalty_reward

        # Normal step cost
        return self.step_cost


    def is_terminal(self, state: int) -> bool:
        """
        Check if state is terminal.

        Args:
            state: State index

        Returns:
            True if terminal state
        """
        pos = self._state_to_pos(state)
        return pos == self.goal_pos


    def _pos_to_state(self, pos: Tuple[int, int]) -> int:
        """
        Convert grid position to state index.

        Args:
            pos: (row, col) position

        Returns:
            State index (0-24)
        """
        row, col = pos
        return row * self.grid_size + col


    def _state_to_pos(self, state: int) -> Tuple[int, int]:
        """
        Convert state index to grid position.

        Args:
            state: State index

        Returns:
            (row, col) position
        """
        row = state // self.grid_size
        col = state % self.grid_size
        return (row, col)


    def _is_valid_pos(self, pos: Tuple[int, int]) -> bool:
        """
        Check if position is valid (in bounds and not obstacle).

        Args:
            pos: (row, col) position

        Returns:
            True if valid position
        """
        r, c = pos

        # In bounds check
        if r < 0 or r >= self.grid_size or c < 0 or c >= self.grid_size:
            return False

        # Obstacle check
        if pos in self.obstacles:
            return False

        return True


    def _get_next_positions(self, pos: Tuple[int, int], action: int) -> List[Tuple[Tuple[int, int], float]]:
        """
        Get possible next positions and probabilities for stochastic transition.

        Args:
            pos: Current position
            action: Action to take

        Returns:
            List of (next_position, probability) tuples
        """

        r, c = pos

        # Action → movement deltas
        # 0=UP, 1=RIGHT, 2=DOWN, 3=LEFT
        action_deltas = {
            0: (-1, 0),   # UP
            1: (0, 1),    # RIGHT
            2: (1, 0),    # DOWN
            3: (0, -1),   # LEFT
        }

        # Perpendicular drift directions
        # left drift and right drift relative to action direction
        drift_map = {
            0: [(0, -1), (0, 1)],   # UP:   left=LEFT  right=RIGHT
            1: [(-1, 0), (1, 0)],   # RIGHT: left=UP   right=DOWN
            2: [(0, 1), (0, -1)],   # DOWN: left=RIGHT right=LEFT
            3: [(1, 0), (-1, 0)],   # LEFT: left=DOWN  right=UP
        }

        intended_delta = action_deltas[action]
        drift_left_delta, drift_right_delta = drift_map[action]

        # List: (candidate_next_pos, probability)
        candidates = []

        # Helper for computing next position (with boundary/obstacle handling)
        def compute_next(p, delta):
            nr, nc = p[0] + delta[0], p[1] + delta[1]
            next_pos = (nr, nc)
            if self._is_valid_pos(next_pos):
                return next_pos
            else:
                return p  # stay if invalid

        # Intended direction (0.8)
        intended_pos = compute_next(pos, intended_delta)
        candidates.append((intended_pos, self.prob_intended))

        # Drift left (0.1)
        drift_left_pos = compute_next(pos, drift_left_delta)
        candidates.append((drift_left_pos, self.prob_drift))

        # Drift right (0.1)
        drift_right_pos = compute_next(pos, drift_right_delta)
        candidates.append((drift_right_pos, self.prob_drift))

        # Merge probabilities for identical next positions
        merged = {}
        for p, prob in candidates:
            if p in merged:
                merged[p] += prob
            else:
                merged[p] = prob

        # Convert dict → list format
        return [(p, merged[p]) for p in merged]


    def _calculate_reward(self, pos: Tuple[int, int]) -> float:
        """
        Calculate reward for entering a position.

        Args:
            pos: Position entered

        Returns:
            Reward value
        """
        # Goal cell → +10
        if pos == self.goal_pos:
            return self.goal_reward

        # Penalty cells → -5
        if pos in self.penalties:
            return self.penalty_reward

        # Otherwise → step cost
        return self.step_cost


    def render(self, value_function: Optional[np.ndarray] = None) -> None:
        """
        Render current state of environment.

        Args:
            value_function: Optional value function to display
        """
        grid = np.full((self.grid_size, self.grid_size), " ")

        # Mark goal, obstacles, penalties, and agent
        for (r, c) in self.obstacles:
            grid[r, c] = "X"

        for (r, c) in self.penalties:
            grid[r, c] = "P"

        gr, gc = self.goal_pos
        grid[gr, gc] = "G"

        ar, ac = self.agent_pos
        grid[ar, ac] = "A"

        # Print grid in text form
        print("\nGridWorld:")
        for r in range(self.grid_size):
            print(" | ".join(grid[r]))
        print()

        # If value function provided, visualize with heatmap
        if value_function is not None:
            import matplotlib.pyplot as plt

            vf_2d = value_function.reshape(self.grid_size, self.grid_size)

            plt.figure(figsize=(4, 4))
            plt.imshow(vf_2d, cmap="viridis", origin="upper")
            plt.colorbar(label="Value")
            plt.title("State-Value Function Heatmap")
            plt.show()
