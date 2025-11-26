"""
Visualization utilities for gridworld and policies.
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import colors
from typing import Optional, Tuple
import os


class GridWorldVisualizer:
    """
    Visualizer for gridworld environment, value functions, and policies.
    """

    def __init__(self, grid_size: int = 5):
        """
        Initialize visualizer.

        Args:
            grid_size: Size of grid
        """
        self.grid_size = grid_size

        # Define special positions
        self.start_pos = (0, 0)
        self.goal_pos = (4, 4)
        self.obstacles = [(1, 2), (2, 1)]
        self.penalties = [(3, 3), (3, 0)]

    def plot_value_function(self, values: np.ndarray, title: str = "Value Function") -> None:
        """
        Plot value function as heatmap.

        Args:
            values: Value function V(s) for each state
            title: Plot title
        """

        # Reshape (25,) → (5,5)
        grid = values.reshape(self.grid_size, self.grid_size)

        plt.figure(figsize=(6, 6))

        # Heatmap
        cmap = plt.cm.viridis
        plt.imshow(grid, cmap=cmap, origin='upper')

        plt.title(title)
        plt.colorbar(label="Value")

        # Mark special cells
        for (r, c) in [self.start_pos]:
            plt.text(c, r, "S", ha='center', va='center', color='white', fontsize=14, fontweight='bold')

        for (r, c) in [self.goal_pos]:
            plt.text(c, r, "G", ha='center', va='center', color='white', fontsize=14, fontweight='bold')

        for (r, c) in self.obstacles:
            plt.text(c, r, "X", ha='center', va='center', color='red', fontsize=14, fontweight='bold')

        for (r, c) in self.penalties:
            plt.text(c, r, "P", ha='center', va='center', color='yellow', fontsize=14, fontweight='bold')

        # Grid lines
        plt.xticks(np.arange(self.grid_size))
        plt.yticks(np.arange(self.grid_size))
        plt.grid(color='black', linestyle='-', linewidth=0.5)
        plt.gca().set_xticks(np.arange(-.5, self.grid_size, 1), minor=True)
        plt.gca().set_yticks(np.arange(-.5, self.grid_size, 1), minor=True)
        plt.grid(which='minor', color='black', linestyle='-', linewidth=0.5)

        plt.tight_layout()

        # Save figure
        save_path = "results/visualizations/value_heatmap.png"
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=200)
        plt.close()

        print(f"Saved: {save_path}")


    def plot_policy(self, policy: np.ndarray, title: str = "Optimal Policy") -> None:
        """
        Plot policy with arrows showing optimal actions.

        Args:
            policy: Array of optimal actions for each state
            title: Plot title
        """

        # Prepare plot
        plt.figure(figsize=(6, 6))
        plt.title(title)

        # Action → arrow direction
        arrow_map = {
            0: (0, -0.4),   # UP
            1: (0.4, 0),    # RIGHT
            2: (0, 0.4),    # DOWN
            3: (-0.4, 0),   # LEFT
        }

        for s in range(self.grid_size * self.grid_size):

            r = s // self.grid_size
            c = s % self.grid_size

            # Special cells → mark text instead of arrow
            if (r, c) == self.start_pos:
                plt.text(c, r, "S", ha='center', va='center',
                        fontsize=14, fontweight='bold', color='white')
                continue

            if (r, c) == self.goal_pos:
                plt.text(c, r, "G", ha='center', va='center',
                        fontsize=14, fontweight='bold', color='white')
                continue

            if (r, c) in self.obstacles:
                plt.text(c, r, "X", ha='center', va='center',
                        fontsize=14, fontweight='bold', color='red')
                continue

            if (r, c) in self.penalties:
                plt.text(c, r, "P", ha='center', va='center',
                        fontsize=14, fontweight='bold', color='yellow')
                continue

            # Draw arrow for policy(s)
            action = policy[s]
            dx, dy = arrow_map[action]

            plt.arrow(
                c, r,        # starting point
                dx, dy,      # direction vector
                head_width=0.15,
                head_length=0.2,
                fc='black',
                ec='black'
            )

        # Grid formatting
        plt.xlim(-0.5, self.grid_size - 0.5)
        plt.ylim(self.grid_size - 0.5, -0.5)  # invert y-axis for top-left (0,0)
        plt.xticks(np.arange(self.grid_size))
        plt.yticks(np.arange(self.grid_size))
        plt.grid(color='black', linestyle='-', linewidth=0.5)

        plt.tight_layout()

        # Save figure
        save_path = "results/visualizations/policy_arrows.png"
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=200)
        plt.close()

        print(f"Saved: {save_path}")


    def plot_q_function(self, q_values: np.ndarray, title: str = "Q-Function") -> None:
        """
        Plot Q-function with multiple subplots for each action.

        Args:
            q_values: Q-function Q(s,a)
            title: Plot title
        """

        actions = ["UP", "RIGHT", "DOWN", "LEFT"]

        # Create figure object explicitly
        fig = plt.figure(figsize=(12, 10))
        fig.suptitle(title, fontsize=16)

        # Draw 4 subplots (one per action)
        for a in range(4):
            ax = fig.add_subplot(2, 2, a + 1)

            # Q(s,a) for action a → reshape to 5×5
            grid = q_values[:, a].reshape(self.grid_size, self.grid_size)

            im = ax.imshow(grid, cmap='viridis', origin='upper')
            ax.set_title(f"Action: {actions[a]}")

            # ----- Mark special cells -----

            # Start
            r, c = self.start_pos
            ax.text(c, r, "S", ha='center', va='center',
                    fontsize=12, fontweight='bold', color='white')

            # Goal
            r, c = self.goal_pos
            ax.text(c, r, "G", ha='center', va='center',
                    fontsize=12, fontweight='bold', color='white')

            # Obstacles
            for (r, c) in self.obstacles:
                ax.text(c, r, "X", ha='center', va='center',
                        fontsize=12, fontweight='bold', color='red')

            # Penalties
            for (r, c) in self.penalties:
                ax.text(c, r, "P", ha='center', va='center',
                        fontsize=12, fontweight='bold', color='yellow')

            # Grid settings
            ax.set_xticks(np.arange(self.grid_size))
            ax.set_yticks(np.arange(self.grid_size))
            ax.grid(color='black', linestyle='-', linewidth=0.5)

            ax.set_xticks(np.arange(-.5, self.grid_size, 1), minor=True)
            ax.set_yticks(np.arange(-.5, self.grid_size, 1), minor=True)
            ax.grid(which='minor', color='black', linestyle='-', linewidth=0.5)


        cbar_ax = fig.add_axes([0.92, 0.15, 0.02, 0.7])  # x, y, width, height
        cbar = fig.colorbar(im, cax=cbar_ax)
        cbar.set_label("Q-value")

        fig.subplots_adjust(
            left=0.07,
            right=0.88,   # Make room for colorbar
            top=0.92,
            bottom=0.07,
            wspace=0.3,
            hspace=0.3
        )

        # Save result
        save_path = "results/visualizations/q_functions.png"
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig.savefig(save_path, dpi=200)
        plt.close(fig)

        print(f"Saved: {save_path}")


    def plot_convergence(self, vi_history: list, qi_history: list) -> None:
        """
        Plot convergence curves for both algorithms.

        Args:
            vi_history: Value iteration convergence history (Bellman errors)
            qi_history: Q-iteration convergence history (Bellman errors)
        """

        plt.figure(figsize=(8, 5))

        plt.plot(vi_history, label="Value Iteration", linewidth=2)
        plt.plot(qi_history, label="Q-Iteration", linewidth=2)

        plt.yscale("log")
        plt.xlabel("Iteration")
        plt.ylabel("Bellman Error (log scale)")
        plt.title("Convergence of Value Iteration and Q-Iteration")
        plt.legend()
        plt.grid(True, which="both", linestyle="--", linewidth=0.5)

        plt.tight_layout()

        save_path = "results/visualizations/convergence.png"
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=200)
        plt.close()

        print(f"Saved: {save_path}")


    def create_comparison_figure(self, vi_values: np.ndarray, qi_values: np.ndarray,
                                vi_policy: np.ndarray, qi_policy: np.ndarray) -> None:
        """
        Create comparison figure showing both algorithms' results.

        Args:
            vi_values: Value function from Value Iteration
            qi_values: Value function from Q-Iteration
            vi_policy: Policy from Value Iteration
            qi_policy: Policy from Q-Iteration
        """

        fig, axes = plt.subplots(2, 2, figsize=(12, 12))
        fig.suptitle("Value Iteration vs Q-Iteration Comparison", fontsize=18)

        def draw_value(ax, values, title):
            grid = values.reshape(self.grid_size, self.grid_size)
            im = ax.imshow(grid, cmap="viridis", origin="upper")
            ax.set_title(title)
            ax.set_xticks(np.arange(self.grid_size))
            ax.set_yticks(np.arange(self.grid_size))
            ax.grid(color='black', linestyle='-', linewidth=0.4)

            # Special cells
            ax.text(0, 0, "S", ha='center', va='center',
                    fontsize=12, fontweight='bold', color='white')
            ax.text(4, 4, "G", ha='center', va='center',
                    fontsize=12, fontweight='bold', color='white')

            for (r, c) in self.obstacles:
                ax.text(c, r, "X", ha='center', va='center',
                        fontsize=12, fontweight='bold', color='red')

            for (r, c) in self.penalties:
                ax.text(c, r, "P", ha='center', va='center',
                        fontsize=12, fontweight='bold', color='yellow')

            return im

        def draw_policy(ax, policy, title):
            ax.set_title(title)

            arrow_map = {
                0: (0, -0.4),   # UP
                1: (0.4, 0),    # RIGHT
                2: (0, 0.4),    # DOWN
                3: (-0.4, 0),   # LEFT
            }

            for s in range(self.grid_size * self.grid_size):
                r = s // self.grid_size
                c = s % self.grid_size

                if (r, c) == self.start_pos:
                    ax.text(c, r, "S", ha='center', va='center',
                            fontsize=14, fontweight='bold', color='white')
                    continue
                if (r, c) == self.goal_pos:
                    ax.text(c, r, "G", ha='center', va='center',
                            fontsize=14, fontweight='bold', color='white')
                    continue
                if (r, c) in self.obstacles:
                    ax.text(c, r, "X", ha='center', va='center',
                            fontsize=14, fontweight='bold', color='red')
                    continue
                if (r, c) in self.penalties:
                    ax.text(c, r, "P", ha='center', va='center',
                            fontsize=14, fontweight='bold', color='yellow')
                    continue

                dx, dy = arrow_map[policy[s]]
                ax.arrow(c, r, dx, dy,
                        head_width=0.15, head_length=0.2,
                        fc='black', ec='black')

            ax.set_xlim(-0.5, self.grid_size - 0.5)
            ax.set_ylim(self.grid_size - 0.5, -0.5)
            ax.set_xticks(np.arange(self.grid_size))
            ax.set_yticks(np.arange(self.grid_size))
            ax.grid(color='black', linestyle='-', linewidth=0.5)

        im1 = draw_value(axes[0, 0], vi_values, "Value Iteration - Value Function")
        im2 = draw_value(axes[0, 1], qi_values, "Q-Iteration - Value Function")

        draw_policy(axes[1, 0], vi_policy, "Value Iteration - Policy")
        draw_policy(axes[1, 1], qi_policy, "Q-Iteration - Policy")

        diff = (vi_policy != qi_policy).reshape(self.grid_size, self.grid_size)
        for r in range(self.grid_size):
            for c in range(self.grid_size):
                if diff[r, c]:
                    axes[1, 1].add_patch(
                        plt.Rectangle((c - 0.5, r - 0.5), 1, 1,
                                    fill=False, edgecolor='cyan', linewidth=2.5)
                    )
                    axes[1, 0].add_patch(
                        plt.Rectangle((c - 0.5, r - 0.5), 1, 1,
                                    fill=False, edgecolor='cyan', linewidth=2.5)
                    )

        # Shared colorbar for value heatmaps
        cbar_ax = fig.add_axes([0.93, 0.25, 0.02, 0.5])  
        cbar = fig.colorbar(im1, cax=cbar_ax)
        cbar.set_label("Value")

        # Adjust layout so colorbar doesn't overlap
        fig.subplots_adjust(
            left=0.08, 
            right=0.92, 
            top=0.92, 
            bottom=0.08, 
            wspace=0.25, 
            hspace=0.25
        )

        # Save figure
        save_path = "results/visualizations/comparison.png"
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=200)
        plt.close()

        print(f"Saved: {save_path}")


def visualize_results():
    """
    Load and visualize saved results from training.
    """
    print("Loading results...")

    # Load saved data
    vi_values = np.load("results/value_iteration_values.npy")
    vi_policy = np.load("results/value_iteration_policy.npy")

    qi_values = np.load("results/q_iteration_values.npy")
    qi_policy = np.load("results/q_iteration_policy.npy")
    q_values = np.load("results/q_iteration_qvalues.npy")

    # load convergence history
    vi_history_path = "results/vi_history.npy"
    qi_history_path = "results/qi_history.npy"

    vi_history = np.load(vi_history_path).tolist() if os.path.isfile(vi_history_path) else []
    qi_history = np.load(qi_history_path).tolist() if os.path.isfile(qi_history_path) else []

    print("Results loaded successfully!")

    # Create visualizer
    viz = GridWorldVisualizer(grid_size=5)

    # Generate visualizations
    print("Generating visualizations...")

    viz.plot_value_function(vi_values, title="Value Iteration - Value Function")
    viz.plot_policy(vi_policy, title="Value Iteration - Optimal Policy")

    viz.plot_value_function(qi_values, title="Q-Iteration - Value Function")
    viz.plot_policy(qi_policy, title="Q-Iteration - Optimal Policy")

    viz.plot_q_function(q_values, title="Q-Iteration - Q Function")

    if len(vi_history) > 0 and len(qi_history) > 0:
        viz.plot_convergence(vi_history, qi_history)

    viz.create_comparison_figure(vi_values, qi_values, vi_policy, qi_policy)

    # Print summary
    print("\n=== Summary Statistics ===")
    print(f"VI Value Function Shape: {vi_values.shape}")
    print(f"QI Value Function Shape: {qi_values.shape}")
    print(f"Policies match: {np.array_equal(vi_policy, qi_policy)}")
    print("All figures saved in results/visualizations/")

if __name__ == '__main__':
    visualize_results()