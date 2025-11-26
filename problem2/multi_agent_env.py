"""
Multi-agent gridworld environment with partial observations and communication.
"""

import numpy as np
from typing import Tuple, Optional, List


class MultiAgentEnv:
    """
    Two-agent cooperative gridworld with partial observations.

    Agents must coordinate to simultaneously reach a target cell.
    Each agent observes a 3x3 local patch and exchanges communication signals.
    """

    def __init__(self, grid_size: Tuple[int, int] = (10, 10), obs_window: int = 3,
                 max_steps: int = 50, seed: Optional[int] = None):
        """
        Initialize multi-agent environment.

        Args:
            grid_size: Tuple defining grid dimensions (default 10x10)
            obs_window: Size of local observation window (must be odd, default 3)
            max_steps: Maximum steps per episode
            seed: Random seed for reproducibility
        """
        self.grid_size = grid_size
        self.obs_window = obs_window
        self.max_steps = max_steps

        if seed is not None:
            np.random.seed(seed)

        # Initialize grid components
        self._initialize_grid()

        # Agent state
        self.agent_positions = [None, None]
        self.comm_signals = [0.0, 0.0]
        self.step_count = 0

    def _initialize_grid(self) -> None:
        """
        Create grid with obstacles and target.

        Grid values:
        - 0: Free cell
        - 1: Obstacle
        - 2: Target
        """
        rows, cols = self.grid_size

        # Create empty grid
        grid = np.zeros((rows, cols), dtype=int)

        # Randomly place up to 6 obstacles (avoid corners)
        num_obstacles = np.random.randint(3, 7)  # between 3 and 6
        obstacle_positions = set()

        forbidden = {(0, 0), (0, cols-1), (rows-1, 0), (rows-1, cols-1)}  # avoid corners

        while len(obstacle_positions) < num_obstacles:
            r = np.random.randint(0, rows)
            c = np.random.randint(0, cols)
            if (r, c) in forbidden:
                continue
            obstacle_positions.add((r, c))

        for (r, c) in obstacle_positions:
            grid[r, c] = 1

        # Randomly place exactly 1 target cell 
        while True:
            tr = np.random.randint(0, rows)
            tc = np.random.randint(0, cols)
            if grid[tr, tc] == 0:  
                grid[tr, tc] = 2
                break

        # save grid
        self.grid = grid


    def reset(self):
        self.step_count = 0
        self._initialize_grid()  

        free_cells = self._find_free_cells()
        idx = np.random.choice(len(free_cells), size=2, replace=False)
        self.agent_positions[0] = free_cells[idx[0]]
        self.agent_positions[1] = free_cells[idx[1]]

        self.comm_signals = [0.0, 0.0]

        obs_A = self._get_observation(0)
        obs_B = self._get_observation(1)
        return obs_A, obs_B


    def step(self, action_A: int, action_B: int, comm_A: float, comm_B: float) -> \
            Tuple[Tuple[np.ndarray, np.ndarray], float, bool]:

        # Update positions
        new_pos_A = self._apply_action(self.agent_positions[0], action_A)
        new_pos_B = self._apply_action(self.agent_positions[1], action_B)

        self.agent_positions[0] = new_pos_A
        self.agent_positions[1] = new_pos_B

        # print("A pos:", self.agent_positions[0], "B pos:", self.agent_positions[1])

        # Store communication signals (used in next obs)
        self.comm_signals = [comm_A, comm_B]

        # Compute reward
        at_target_A = self.grid[self.agent_positions[0][0], self.agent_positions[0][1]] == 2
        at_target_B = self.grid[self.agent_positions[1][0], self.agent_positions[1][1]] == 2

        if at_target_A and at_target_B:
            reward = 10.0
        elif at_target_A or at_target_B:
            reward = 2.0
        else:
            reward = -0.1

        # Step count update
        self.step_count += 1
        # print("step_count:", self.step_count)

        # Check termination
        done = (at_target_A and at_target_B) or (self.step_count >= self.max_steps)

        if done:
            obs_A = self._get_observation(0)
            obs_B = self._get_observation(1)
            return (obs_A, obs_B), reward, True

        # Normal next state
        obs_A = self._get_observation(0)
        obs_B = self._get_observation(1)

        return (obs_A, obs_B), reward, False



    def _get_observation(self, agent_idx: int) -> np.ndarray:
        r, c = self.agent_positions[agent_idx]

        half = self.obs_window // 2
        patch = []

        for dr in range(-half, half + 1):
            for dc in range(-half, half + 1):
                nr, nc = r + dr, c + dc
                if 0 <= nr < self.grid_size[0] and 0 <= nc < self.grid_size[1]:
                    patch.append(self.grid[nr, nc])
                else:
                    patch.append(-1)

        patch = np.array(patch, dtype=float)

        other_idx = 1 - agent_idx
        comm = float(self.comm_signals[other_idx])

        pos1 = np.array(self.agent_positions[0], dtype=float)
        pos2 = np.array(self.agent_positions[1], dtype=float)
        dist = np.linalg.norm(pos1 - pos2)

        max_dist = np.linalg.norm(np.array(self.grid_size, dtype=float) - 1)
        norm_dist = dist / max_dist

        obs = np.concatenate([patch, [comm, norm_dist]])
        return obs.astype(np.float32)


    def _is_valid_position(self, pos: Tuple[int, int]) -> bool:
        r, c = pos

        if not (0 <= r < self.grid_size[0] and 0 <= c < self.grid_size[1]):
            return False

        if self.grid[r, c] == 1:
            return False

        return True


    def _apply_action(self, pos, action):
        r, c = pos
        nr, nc = r, c

        if action == 0:       # up
            nr -= 1
        elif action == 1:     # down
            nr += 1
        elif action == 2:     # left
            nc -= 1
        elif action == 3:     # right
            nc += 1
        elif action == 4:     # stay
            pass

        # boundary check
        if nr < 0 or nr >= self.grid_size[0] or nc < 0 or nc >= self.grid_size[1]:
            return (r, c)

        # obstacle check
        if self.grid[nr, nc] == 1:   # 1 = obstacle
            return (r, c)

        return (nr, nc)


    def _find_free_cells(self) -> List[Tuple[int, int]]:
        free_cells = []
        rows, cols = self.grid_size

        for r in range(rows):
            for c in range(cols):
                if self.grid[r, c] == 0:
                    free_cells.append((r, c))

        return free_cells


    def render(self) -> None:
        rows, cols = self.grid_size
        grid_display = [["." for _ in range(cols)] for _ in range(rows)]

        for r in range(rows):
            for c in range(cols):
                if self.grid[r, c] == 1:
                    grid_display[r][c] = "X"
                elif self.grid[r, c] == 2:
                    grid_display[r][c] = "T"

        ar, ac = self.agent_positions[0]
        br, bc = self.agent_positions[1]

        grid_display[ar][ac] = "A"
        grid_display[br][bc] = "B"

        print("\n--- Environment ---")
        for r in range(rows):
            print(" ".join(grid_display[r]))

        print(f"Comm A→B: {self.comm_signals[0]:.3f} | Comm B→A: {self.comm_signals[1]:.3f}")
        print(f"Step: {self.step_count}/{self.max_steps}")


    def _get_observation_from_position(self, pos):
        r, c = pos
        half = self.obs_window // 2
        patch = []

        for dr in range(-half, half + 1):
            for dc in range(-half, half + 1):
                nr, nc = r + dr, c + dc
                if 0 <= nr < self.grid_size[0] and 0 <= nc < self.grid_size[1]:
                    patch.append(self.grid[nr, nc])
                else:
                    patch.append(-1)

        comm_dummy = 0.0
        dist_dummy = 0.0

        obs = np.concatenate([np.array(patch), [comm_dummy, dist_dummy]])
        return obs.astype(np.float32)
