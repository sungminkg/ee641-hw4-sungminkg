"""
Value Iteration algorithm for solving MDPs.
"""

import numpy as np
from typing import Tuple, Optional
from environment import GridWorldEnv


class ValueIteration:
    """
    Value Iteration solver for gridworld MDP.

    Computes optimal value function V* using dynamic programming.
    """

    def __init__(self, env: GridWorldEnv, gamma: float = 0.95, epsilon: float = 1e-4):
        """
        Initialize Value Iteration solver.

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
        Run value iteration until convergence.

        Returns:
            values: Converged value function V(s)
            n_iterations: Number of iterations until convergence
            history: Bellman error per iteration
        """

        # Initialize V(s) = 0 for all states
        values = np.zeros(self.n_states)

        # Bellman error history
        history = []

        for it in range(max_iterations):
            new_values = np.zeros_like(values)

            # Bellman backup for every state
            for s in range(self.n_states):
                new_values[s] = self.bellman_backup(s, values)

            # Compute Bellman error = max |V_new - V_old|
            max_diff = np.max(np.abs(new_values - values))
            history.append(max_diff)

            # Check convergence
            if max_diff < self.epsilon:
                return new_values, it + 1, history

            values = new_values

        # If max_iterations reached without convergence
        return values, max_iterations, history


    def compute_q_values(self, state: int, values: np.ndarray) -> np.ndarray:
        """
        Compute Q-values for all actions in a state.

        Args:
            state: State index
            values: Current value function

        Returns:
            q_values: Array of Q(s,a) for each action
        """
        q_values = np.zeros(self.n_actions)

        for a in range(self.n_actions):

            transitions = self.env.get_transition_prob(state, a)

            q_val = 0.0
            for next_state, prob in transitions.items():
                reward = self.env.get_reward(state, a, next_state)
                q_val += prob * (reward + self.gamma * values[next_state])

            q_values[a] = q_val

        return q_values


    def extract_policy(self, values: np.ndarray) -> np.ndarray:
        """
        Extract optimal policy from value function.

        Args:
            values: Optimal value function

        Returns:
            policy: Array of optimal actions for each state
        """

        policy = np.zeros(self.n_states, dtype=int)

        for s in range(self.n_states):
            q_vals = self.compute_q_values(s, values)
            policy[s] = np.argmax(q_vals)

        return policy


    def bellman_backup(self, state: int, values: np.ndarray) -> float:
        """
        Perform Bellman backup for a single state.

        Args:
            state: State index
            values: Current value function

        Returns:
            Updated value for state
        """

        # Terminal state → value = 0
        if self.env.is_terminal(state):
            return 0.0

        # Compute Q(s,a) for all actions
        q_values = self.compute_q_values(state, values)

        # Bellman optimality: V(s) = max_a Q(s,a)
        return np.max(q_values)


    def compute_bellman_error(self, values: np.ndarray) -> float:
        """
        Compute Bellman error for current value function.

        Bellman error = max_s |V(s) - max_a Q(s,a)|

        Args:
            values: Current value function

        Returns:
            Maximum Bellman error across all states
        """
        max_error = 0.0

        for s in range(self.n_states):
            updated_v = self.bellman_backup(s, values)
            error = abs(updated_v - values[s])
            if error > max_error:
                max_error = error

        return max_error
