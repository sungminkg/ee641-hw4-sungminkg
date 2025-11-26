"""
Evaluation script for trained multi-agent models.
"""

import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from typing import Tuple, List, Dict
import json
import os
from multi_agent_env import MultiAgentEnv
from models import AgentDQN


class MultiAgentEvaluator:
    """
    Evaluator for analyzing trained multi-agent policies.
    """

    def __init__(self, env: MultiAgentEnv, model_A: nn.Module, model_B: nn.Module):
        """
        Initialize evaluator.

        Args:
            env: Multi-agent environment
            model_A: Trained model for Agent A
            model_B: Trained model for Agent B
        """
        self.env = env
        self.model_A = model_A
        self.model_B = model_B
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Move models to device and set to evaluation mode
        self.model_A.to(self.device)
        self.model_B.to(self.device)
        self.model_A.eval()
        self.model_B.eval()

    def run_episode(self, render: bool = False) -> Tuple[float, bool, Dict]:

        state_A, state_B = self.env.reset()
        done = False
        episode_reward = 0.0
        success = False

        positions_A = []
        positions_B = []
        comm_A_list = []
        comm_B_list = []

        while not done:
            if render:
                self.env.render()

            # Convert obs to tensor for forward pass
            obs_A = torch.tensor(state_A, dtype=torch.float32, device=self.device).unsqueeze(0)
            obs_B = torch.tensor(state_B, dtype=torch.float32, device=self.device).unsqueeze(0)

            with torch.no_grad():
                q_A, comm_A = self.model_A(obs_A)
                q_B, comm_B = self.model_B(obs_B)

            action_A = torch.argmax(q_A, dim=1).item()
            action_B = torch.argmax(q_B, dim=1).item()

            comm_A_val = comm_A.item()
            comm_B_val = comm_B.item()

            (next_A, next_B), reward, done = \
                self.env.step(action_A, action_B, comm_A_val, comm_B_val)

            episode_reward += reward

            # Success check
            if reward == 10.0:
                success = True

            # Track trajectories + communication
            positions_A.append(self.env.agent_positions[0])
            positions_B.append(self.env.agent_positions[1])
            comm_A_list.append(comm_A_val)
            comm_B_list.append(comm_B_val)

            state_A = next_A
            state_B = next_B

        info = {
            "positions_A": positions_A,
            "positions_B": positions_B,
            "communication_A": comm_A_list,
            "communication_B": comm_B_list,
            "steps": len(positions_A)
        }

        return episode_reward, success, info


    def evaluate_performance(self, num_episodes: int = 100) -> Dict:

        rewards = []
        successes = []
        path_lengths_A = []
        path_lengths_B = []
        coordination_gaps = []   # |step_A - step_B|

        for _ in range(num_episodes):
            reward, success, info = self.run_episode(render=False)

            rewards.append(reward)
            successes.append(int(success))

            traj_A = info["positions_A"]
            traj_B = info["positions_B"]

            path_lengths_A.append(len(traj_A))
            path_lengths_B.append(len(traj_B))

            # Coordination efficiency:
            # Find first time each agent arrives at target
            target_pos = tuple(np.argwhere(self.env.grid == 2)[0])

            step_A = next((i for i, p in enumerate(traj_A) if p == tuple(target_pos)), None)
            step_B = next((i for i, p in enumerate(traj_B) if p == tuple(target_pos)), None)

            if step_A is not None and step_B is not None:
                coordination_gaps.append(abs(step_A - step_B))

        stats = {
            "mean_reward": float(np.mean(rewards)),
            "reward_std": float(np.std(rewards)),
            "success_rate": float(np.mean(successes)),
            "avg_path_length_A": float(np.mean(path_lengths_A)),
            "avg_path_length_B": float(np.mean(path_lengths_B)),
            "avg_coordination_gap": float(np.mean(coordination_gaps)) if len(coordination_gaps) > 0 else None,
            "episodes_evaluated": num_episodes
        }

        return stats


    def analyze_communication(self, num_episodes: int = 20) -> Dict:

        all_comm_A = []
        all_comm_B = []
        all_distances = []

        for _ in range(num_episodes):
            reward, success, info = self.run_episode(render=False)

            comm_A_list = info["communication_A"]
            comm_B_list = info["communication_B"]

            # Collect communication signals
            all_comm_A.extend(comm_A_list)
            all_comm_B.extend(comm_B_list)

            # Compute distances per step (for correlation analysis)
            for pos_A, pos_B in zip(info["positions_A"], info["positions_B"]):
                dist = np.linalg.norm(np.array(pos_A) - np.array(pos_B))
                all_distances.append(dist)

        comm_A_arr = np.array(all_comm_A)
        comm_B_arr = np.array(all_comm_B)
        dist_arr = np.array(all_distances)

        # Magnitude / variance
        magnitude_stats = {
            "mean_A": float(np.mean(comm_A_arr)),
            "std_A": float(np.std(comm_A_arr)),
            "mean_B": float(np.mean(comm_B_arr)),
            "std_B": float(np.std(comm_B_arr)),
        }

        # Correlation between A and B signals
        if len(comm_A_arr) > 1:
            correlation = float(np.corrcoef(comm_A_arr, comm_B_arr)[0, 1])
        else:
            correlation = None

        # Correlation with distance (strategy indicator)
        if len(dist_arr) > 1:
            corr_A_dist = float(np.corrcoef(comm_A_arr, dist_arr)[0, 1])
            corr_B_dist = float(np.corrcoef(comm_B_arr, dist_arr)[0, 1])
        else:
            corr_A_dist = None
            corr_B_dist = None

        # Simple strategy inference
        strategy = "unknown"
        if correlation is not None:
            if correlation > 0.5:
                strategy = "synchronized signaling"
            elif correlation < -0.5:
                strategy = "opposite role signaling"

        if corr_A_dist is not None:
            if corr_A_dist < -0.3 or corr_B_dist < -0.3:
                strategy = "proximity-based signaling"

        results = {
            "magnitude": magnitude_stats,
            "correlation_A_B": correlation,
            "correlation_comm_distance_A": corr_A_dist,
            "correlation_comm_distance_B": corr_B_dist,
            "inferred_strategy": strategy,
            "num_samples": len(comm_A_arr)
        }

        return results


    def visualize_trajectory(self, save_path: str = 'results/trajectory.png') -> None:

        reward, success, info = self.run_episode(render=False)

        traj_A = info["positions_A"]
        traj_B = info["positions_B"]

        grid = self.env.grid
        rows, cols = grid.shape

        # Extract the target position
        target_pos = tuple(np.argwhere(grid == 2)[0])

        # Convert trajectories for plotting
        xs_A = [p[1] for p in traj_A]
        ys_A = [p[0] for p in traj_A]
        xs_B = [p[1] for p in traj_B]
        ys_B = [p[0] for p in traj_B]

        plt.figure(figsize=(6, 6))

        # Background grid
        for r in range(rows):
            for c in range(cols):
                cell = grid[r, c]
                if cell == 1:
                    plt.gca().add_patch(plt.Rectangle((c, r), 1, 1, color="black"))
                elif cell == 2:
                    plt.gca().add_patch(plt.Rectangle((c, r), 1, 1, color="gold"))
                else:
                    plt.gca().add_patch(plt.Rectangle((c, r), 1, 1, edgecolor="lightgray", facecolor="white"))

        # Plot A path (blue)
        plt.plot(xs_A, ys_A, color="blue", linewidth=2, label="Agent A Path")
        plt.scatter(xs_A[0], ys_A[0], color="blue", marker="o", s=80, label="A Start")
        plt.scatter(xs_A[-1], ys_A[-1], color="blue", marker="x", s=100, label="A End")

        # Plot B path (red)
        plt.plot(xs_B, ys_B, color="red", linewidth=2, label="Agent B Path")
        plt.scatter(xs_B[0], ys_B[0], color="red", marker="o", s=80, label="B Start")
        plt.scatter(xs_B[-1], ys_B[-1], color="red", marker="x", s=100, label="B End")

        # Mark coordination point (if success)
        if success:
            tx, ty = target_pos[1], target_pos[0]
            plt.scatter(tx, ty, color="green", marker="*", s=250, label="Coordination Point")

        plt.title("Agent Trajectories")
        plt.gca().invert_yaxis()  # Align origin at top-left like grid
        plt.gca().set_aspect('equal', adjustable='box')
        plt.xticks(range(cols))
        plt.yticks(range(rows))
        plt.grid(False)
        plt.legend(loc="upper right")

        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path)
        plt.close()


    def plot_communication_heatmap(self, save_path: str = 'results/comm_heatmap.png') -> None:

        grid = self.env.grid
        rows, cols = grid.shape

        comm_map_A = np.zeros((rows, cols))
        comm_map_B = np.zeros((rows, cols))

        target_pos = tuple(np.argwhere(grid == 2)[0])

        # For correlation analysis
        distances = []
        comm_values_A = []
        comm_values_B = []

        # Evaluate comm signal at each free cell
        for r in range(rows):
            for c in range(cols):

                # Only evaluate valid, non-obstacle cells
                if grid[r, c] == 1:
                    comm_map_A[r, c] = np.nan
                    comm_map_B[r, c] = np.nan
                    continue

                # Fake an observation so the model thinks the agent is at (r, c)
                obs = self.env._get_observation_from_position((r, c))
                obs_tensor = torch.tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)

                with torch.no_grad():
                    _, comm_A = self.model_A(obs_tensor)
                    _, comm_B = self.model_B(obs_tensor)

                ca = comm_A.item()
                cb = comm_B.item()

                comm_map_A[r, c] = ca
                comm_map_B[r, c] = cb

                dist = np.linalg.norm(np.array([r, c]) - np.array(target_pos))
                distances.append(dist)
                comm_values_A.append(ca)
                comm_values_B.append(cb)

        # Correlation with distance
        distances = np.array(distances)
        comm_values_A = np.array(comm_values_A)
        comm_values_B = np.array(comm_values_B)

        corr_A = float(np.corrcoef(distances, comm_values_A)[0, 1])
        corr_B = float(np.corrcoef(distances, comm_values_B)[0, 1])

        fig, axes = plt.subplots(1, 2, figsize=(12, 5))

        im1 = axes[0].imshow(comm_map_A, cmap='viridis', origin='upper')
        axes[0].set_title(f"Agent A Communication\nCorr(dist)={corr_A:.2f}")
        plt.colorbar(im1, ax=axes[0])

        im2 = axes[1].imshow(comm_map_B, cmap='viridis', origin='upper')
        axes[1].set_title(f"Agent B Communication\nCorr(dist)={corr_B:.2f}")
        plt.colorbar(im2, ax=axes[1])

        # Mark target
        tx, ty = target_pos[1], target_pos[0]
        for ax in axes:
            ax.scatter(tx, ty, color='gold', marker='*', s=200, label="Target")
            ax.legend()

        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path)
        plt.close()


    def test_generalization(self, num_configs: int = 10) -> Dict:

        general_rewards = []
        general_successes = []
        config_stats = []

        for i in range(num_configs):

            # Generate a new random grid configuration
            self.env._initialize_grid()

            # Evaluate model on this configuration
            stats = self.evaluate_performance(num_episodes=20)

            general_rewards.append(stats["mean_reward"])
            general_successes.append(stats["success_rate"])
            config_stats.append(stats)

        # Overall generalization stats
        overall_reward = float(np.mean(general_rewards))
        overall_success = float(np.mean(general_successes))

        results = {
            "generalization_mean_reward": overall_reward,
            "generalization_success_rate": overall_success,
            "per_config_stats": config_stats,
            "num_test_configs": num_configs
        }

        return results



def load_trained_models(checkpoint_dir: str) -> Tuple[nn.Module, nn.Module]:

    checkpoint = torch.load(checkpoint_dir, map_location="cuda")

    model_A = AgentDQN(input_dim=11, hidden_dim=64, num_actions=5)
    model_B = AgentDQN(input_dim=11, hidden_dim=64, num_actions=5)

    model_A.load_state_dict(checkpoint["network_A"])
    model_B.load_state_dict(checkpoint["network_B"])

    model_A.eval()
    model_B.eval()

    return model_A, model_B



def create_evaluation_report(results: Dict, save_path: str = 'results/evaluation_report.json') -> None:

    report = {
        "summary": {
            "overall_mean_reward": results.get("performance", {}).get("mean_reward", None),
            "overall_success_rate": results.get("performance", {}).get("success_rate", None),
            "generalization_success_rate": results.get("generalization", {}).get("generalization_success_rate", None),
            "strategy": results.get("communication", {}).get("inferred_strategy", None),
        },
        "detailed_results": results
    }

    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    with open(save_path, "w") as f:
        json.dump(report, f, indent=4)

    print(f"Saved evaluation report to {save_path}")



def main():
    """
    Run full evaluation suite on trained models.
    """

    checkpoint_path = "results/checkpoints/episode_5000.pth"
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    # Load trained models
    model_A, model_B = load_trained_models(checkpoint_path)

    # Create environment (seed not needed for evaluation)
    env = MultiAgentEnv(grid_size=(10, 10), obs_window=3, max_steps=50)

    # Initialize evaluator
    evaluator = MultiAgentEvaluator(env, model_A, model_B)

    # Run performance evaluation
    performance_results = evaluator.evaluate_performance(num_episodes=100)
    print("[Evaluation] Performance:", performance_results)

    # Analyze communication behavior
    communication_results = evaluator.analyze_communication(num_episodes=20)
    print("[Evaluation] Communication Analysis:", communication_results)

    # Test generalization across new maps
    generalization_results = evaluator.test_generalization(num_configs=10)
    print("[Evaluation] Generalization:", generalization_results)

    # Create visualizations
    evaluator.visualize_trajectory(save_path="results/trajectory.png")
    evaluator.plot_communication_heatmap(save_path="results/comm_heatmap.png")

    # Aggregate results into one dict
    full_results = {
        "performance": performance_results,
        "communication": communication_results,
        "generalization": generalization_results
    }

    # Save JSON report
    create_evaluation_report(full_results, save_path="results/evaluation_report.json")

    print("\nEvaluation complete. All results saved in 'results/' directory.")


if __name__ == '__main__':
    main()