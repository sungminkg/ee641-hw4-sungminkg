"""
Experience replay buffer for multi-agent DQN training.
"""

import numpy as np
import random
from typing import Tuple, List, Optional
from collections import deque


class ReplayBuffer:
    """
    Experience replay buffer for storing and sampling transitions.

    Stores joint experiences from both agents for coordinated learning.
    """

    def __init__(self, capacity: int = 10000, seed: Optional[int] = None):
        """
        Initialize replay buffer.

        Args:
            capacity: Maximum number of transitions to store
            seed: Random seed for sampling
        """
        self.capacity = capacity
        self.buffer = deque(maxlen=capacity)

        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)

    def push(self, state_A: np.ndarray, state_B: np.ndarray,
            action_A: int, action_B: int,
            comm_A: float, comm_B: float,
            reward: float,
            next_state_A: np.ndarray, next_state_B: np.ndarray,
            done: bool) -> None:

        transition = (
            state_A, state_B,
            action_A, action_B,
            comm_A, comm_B,
            reward,
            next_state_A, next_state_B,
            done
        )

        self.buffer.append(transition)


    def sample(self, batch_size: int) -> Tuple:
        batch = random.sample(self.buffer, batch_size)

        state_A, state_B = [], []
        action_A, action_B = [], []
        comm_A, comm_B = [], []
        rewards = []
        next_state_A, next_state_B = [], []
        dones = []

        for transition in batch:
            sA, sB, aA, aB, cA, cB, r, nsA, nsB, d = transition

            state_A.append(sA)
            state_B.append(sB)
            action_A.append(aA)
            action_B.append(aB)
            comm_A.append(cA)
            comm_B.append(cB)
            rewards.append(r)
            next_state_A.append(nsA)
            next_state_B.append(nsB)
            dones.append(d)

        return (
            np.array(state_A, dtype=np.float32),
            np.array(state_B, dtype=np.float32),
            np.array(action_A, dtype=np.int64),
            np.array(action_B, dtype=np.int64),
            np.array(comm_A, dtype=np.float32),
            np.array(comm_B, dtype=np.float32),
            np.array(rewards, dtype=np.float32),
            np.array(next_state_A, dtype=np.float32),
            np.array(next_state_B, dtype=np.float32),
            np.array(dones, dtype=np.float32),
        )


    def __len__(self) -> int:
        """
        Get current size of buffer.

        Returns:
            Number of transitions in buffer
        """
        return len(self.buffer)


class PrioritizedReplayBuffer:
    """
    Prioritized experience replay for importance sampling.

    Samples transitions based on TD-error magnitude.
    """

    def __init__(self, capacity: int = 10000, alpha: float = 0.6,
                beta_start: float = 0.4, beta_steps: int = 100000,
                seed: Optional[int] = None):
        super().__init__()

        self.capacity = capacity
        self.alpha = alpha
        self.beta = beta_start
        self.beta_start = beta_start
        self.beta_steps = beta_steps
        self.frame = 1  # used to anneal beta

        # Data storage
        self.data = [None] * capacity
        self.write = 0
        self.size = 0

        # Priority sum-tree
        # Tree structure: leaf nodes store priorities,
        # parent nodes store sum of children.
        self.tree = np.zeros(2 * capacity - 1, dtype=np.float32)

        # Random seed
        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)


    def push(self, *args, **kwargs) -> None:
        # Store transition in data array
        idx = self.write
        self.data[idx] = (args, kwargs)

        # Compute tree leaf index
        leaf_idx = idx + (self.capacity - 1)

        # New transition gets max priority so it will be sampled soon
        max_priority = self.tree[-self.capacity:].max()
        if max_priority == 0:
            max_priority = 1.0  # if buffer empty, give non-zero priority

        # Update priority tree
        self.update_priorities([leaf_idx], np.array([max_priority], dtype=np.float32))

        # Move pointer
        self.write = (self.write + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)


    def sample(self, batch_size: int) -> Tuple:
        # Anneal β toward 1.0
        self.beta = min(1.0, self.beta_start + (1.0 - self.beta_start) * (self.frame / self.beta_steps))
        self.frame += 1

        segment = self.tree[0] / batch_size
        indices = []
        priorities = []
        transitions = []

        for i in range(batch_size):
            a = segment * i
            b = segment * (i + 1)
            s = random.uniform(a, b)

            idx = self._retrieve(0, s)
            indices.append(idx)
            priorities.append(self.tree[idx])

            data_index = idx - (self.capacity - 1)
            transitions.append(self.data[data_index])

        priorities = np.array(priorities, dtype=np.float32)
        probs = priorities / self.tree[0]

        # Importance sampling weights
        weights = (self.size * probs) ** (-self.beta)
        weights /= weights.max()  # normalize

        return transitions, weights.astype(np.float32), indices

    def update_priorities(self, indices: List[int], priorities: np.ndarray) -> None:
        # Apply α exponent (p_i = priority^alpha)
        priorities = (priorities + 1e-6) ** self.alpha

        for idx, p in zip(indices, priorities):
            change = p - self.tree[idx]
            self.tree[idx] = p

            # Propagate update up the tree
            parent = (idx - 1) // 2
            while parent >= 0:
                self.tree[parent] += change
                if parent == 0:
                    break
                parent = (parent - 1) // 2
