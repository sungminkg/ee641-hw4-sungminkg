"""
Q-Iteration algorithm for solving MDPs.
"""

import numpy as np
from typing import Tuple, Optional
from environment import GridWorldEnv


class QIteration:
    """
    Q-Iteration solver for gridworld MDP.

    Computes optimal action-value function Q* using dynamic programming.
    """

    def __init__(self, env: GridWorldEnv, gamma: float = 0.95, epsilon: float = 1e-4):
        """
        Initialize Q-Iteration solver.

        Args:
            env: GridWorld environment
            gamma: Discount factor
            epsilon: Convergence threshold
        """
        self.env = env
        self.gamma = gamma
        self.epsilon = epsilon
        self.n_states = env.grid_size ** 2
        self.n_actions = env.action_space


    def solve(self, max_iterations: int = 1000) -> Tuple[np.ndarray, int, list]:
        """
        Run Q-iteration until convergence.

        Args:
            max_iterations: Maximum number of iterations

        Returns:
            q_values: Converged Q-function Q(s,a)
            n_iterations: Number of iterations until convergence
            history: List of Bellman errors per iteration
        """

        # Initialize Q(s,a) = 0
        q_values = np.zeros((self.n_states, self.n_actions))

        history = []

        for it in range(max_iterations):
            q_new = np.zeros_like(q_values)

            # Bellman update for all state-action pairs
            for s in range(self.n_states):
                for a in range(self.n_actions):
                    q_new[s, a] = self.bellman_update(s, a, q_values)

            # Convergence check: max |Q_new - Q_old|
            max_diff = np.max(np.abs(q_new - q_values))
            history.append(max_diff)  

            if max_diff < self.epsilon:
                return q_new, it + 1, history

            q_values = q_new

        return q_values, max_iterations, history



    def bellman_update(self, state: int, action: int, q_values: np.ndarray) -> float:
        """
        Compute updated Q-value for a state-action pair.

        Args:
            state: State index
            action: Action index
            q_values: Current Q-function

        Returns:
            Updated Q-value for (s,a)
        """

        # Get transition probabilities for P(s'|s,a)
        transitions = self.env.get_transition_prob(state, action)

        updated_q = 0.0

        # For each possible next state
        for next_state, prob in transitions.items():

            # Reward R(s,a,s')
            reward = self.env.get_reward(state, action, next_state)

            # max_a' Q(s', a')
            max_next_q = np.max(q_values[next_state])

            # Bellman update accumulation
            updated_q += prob * (reward + self.gamma * max_next_q)

        return updated_q


    def extract_policy(self, q_values: np.ndarray) -> np.ndarray:
        """
        Extract optimal policy from Q-function.

        Args:
            q_values: Optimal Q-function

        Returns:
            policy: Array of optimal actions for each state
        """

        # For each state take argmax over actions
        policy = np.argmax(q_values, axis=1)

        return policy


    def extract_values(self, q_values: np.ndarray) -> np.ndarray:
        """
        Extract value function from Q-function.

        Args:
            q_values: Q-function

        Returns:
            values: State value function V(s) = max_a Q(s,a)
        """

        values = np.max(q_values, axis=1)
        return values


    def compute_bellman_error(self, q_values: np.ndarray) -> float:
        """
        Compute Bellman error for current Q-function.

        Args:
            q_values: Current Q-function

        Returns:
            Maximum Bellman error across all state-action pairs
        """
        max_error = 0.0

        for s in range(self.n_states):
            for a in range(self.n_actions):

                # Bellman backup value for (s,a)
                updated_q = self.bellman_update(s, a, q_values)

                # Absolute difference from current Q(s,a)
                error = abs(updated_q - q_values[s, a])

                if error > max_error:
                    max_error = error

        return max_error
