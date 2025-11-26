"""
Training script for multi-agent DQN with communication.
"""

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import numpy as np
import argparse
import json
import os
from typing import Tuple, Optional
from multi_agent_env import MultiAgentEnv
from models import AgentDQN
from replay_buffer import ReplayBuffer


def apply_observation_mask(obs: np.ndarray, mode: str) -> np.ndarray:
    obs = obs.copy()

    if mode == 'independent':
        obs[9] = 0.0
        obs[10] = 0.0
    elif mode == 'comm':
        obs[10] = 0.0
    # mode == 'full': do nothing

    return obs



class MultiAgentTrainer:
    """
    Trainer for multi-agent DQN system.

    Handles training loop, exploration, and network updates.
    """

    def __init__(self, env: MultiAgentEnv, args):
        self.env = env
        self.args = args

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Initialize networks
        self.network_A = AgentDQN(
            input_dim=11,
            hidden_dim=args.hidden_dim,
            num_actions=5
        ).to(self.device)

        self.network_B = AgentDQN(
            input_dim=11,
            hidden_dim=args.hidden_dim,
            num_actions=5
        ).to(self.device)

        # Target networks
        self.target_A = AgentDQN(
            input_dim=11,
            hidden_dim=args.hidden_dim,
            num_actions=5
        ).to(self.device)

        self.target_B = AgentDQN(
            input_dim=11,
            hidden_dim=args.hidden_dim,
            num_actions=5
        ).to(self.device)

        # Copy initial weights
        self.target_A.load_state_dict(self.network_A.state_dict())
        self.target_B.load_state_dict(self.network_B.state_dict())

        # Optimizers
        self.optimizer_A = optim.Adam(self.network_A.parameters(), lr=args.lr)
        self.optimizer_B = optim.Adam(self.network_B.parameters(), lr=args.lr)

        # Replay buffer
        self.buffer = ReplayBuffer(capacity=10000, seed=args.seed)

        # Epsilon-greedy exploration
        self.epsilon = args.epsilon_start


    def select_action(self, state: np.ndarray, network: nn.Module,
                    epsilon: float) -> Tuple[int, float]:

        masked_state = apply_observation_mask(state, self.args.mode)
        state_tensor = torch.tensor(masked_state, dtype=torch.float32).unsqueeze(0).to(self.device)

        if np.random.rand() < epsilon:
            action = np.random.randint(0, 5)
            with torch.no_grad():
                _, comm = network(state_tensor)
            comm_signal = comm.item()
        else:
            with torch.no_grad():
                q_values, comm = network(state_tensor)
            action = q_values.argmax(dim=1).item()
            comm_signal = comm.item()

        return action, comm_signal


    def update_networks(self, batch_size: int) -> float:

        if len(self.buffer) < batch_size:
            return 0.0

        (state_A, state_B,
        action_A, action_B,
        comm_A, comm_B,
        rewards,
        next_state_A, next_state_B,
        dones) = self.buffer.sample(batch_size)

        state_A = torch.tensor(state_A, dtype=torch.float32).to(self.device)
        state_B = torch.tensor(state_B, dtype=torch.float32).to(self.device)
        next_state_A = torch.tensor(next_state_A, dtype=torch.float32).to(self.device)
        next_state_B = torch.tensor(next_state_B, dtype=torch.float32).to(self.device)

        action_A = torch.tensor(action_A, dtype=torch.int64).to(self.device)
        action_B = torch.tensor(action_B, dtype=torch.int64).to(self.device)

        rewards = torch.tensor(rewards, dtype=torch.float32).to(self.device)
        dones = torch.tensor(dones, dtype=torch.float32).to(self.device)

        # Current Q-values
        qA, _ = self.network_A(state_A)
        qB, _ = self.network_B(state_B)

        qA = qA.gather(1, action_A.unsqueeze(1)).squeeze(1)
        qB = qB.gather(1, action_B.unsqueeze(1)).squeeze(1)

        # Target Q-values
        with torch.no_grad():
            next_qA, _ = self.target_A(next_state_A)
            next_qB, _ = self.target_B(next_state_B)

            max_next_qA = next_qA.max(dim=1)[0]
            max_next_qB = next_qB.max(dim=1)[0]

            target_A = rewards + self.args.gamma * (1 - dones) * max_next_qA
            target_B = rewards + self.args.gamma * (1 - dones) * max_next_qB

        # Loss
        loss_A = F.mse_loss(qA, target_A)
        loss_B = F.mse_loss(qB, target_B)
        loss = loss_A + loss_B

        # Backprop
        self.optimizer_A.zero_grad()
        self.optimizer_B.zero_grad()
        loss.backward()
        self.optimizer_A.step()
        self.optimizer_B.step()

        return loss.item()


    def train_episode(self) -> Tuple[float, bool]:
        state_A, state_B = self.env.reset()
        episode_reward = 0.0
        done = False
        success = False

        while not done:
            action_A, comm_A = self.select_action(state_A, self.network_A, self.epsilon)
            action_B, comm_B = self.select_action(state_B, self.network_B, self.epsilon)

            (next_state_A, next_state_B), reward, done = \
                self.env.step(action_A, action_B, comm_A, comm_B)

            self.buffer.push(state_A, state_B,
                            action_A, action_B,
                            comm_A, comm_B,
                            reward,
                            next_state_A, next_state_B,
                            done)

            if len(self.buffer) >= self.args.batch_size:
                self.update_networks(self.args.batch_size)

            state_A = next_state_A
            state_B = next_state_B
            episode_reward += reward

            if reward == 10.0:
                success = True
        return episode_reward, success


    def train(self) -> None:

        os.makedirs("results", exist_ok=True)
        os.makedirs("results/checkpoints", exist_ok=True)
        os.makedirs("results/logs", exist_ok=True)

        rewards_log = []
        success_log = []

        for episode in range(1, self.args.num_episodes + 1):
            episode_reward, success = self.train_episode()
            rewards_log.append(episode_reward)
            success_log.append(int(success))

            # Epsilon decay
            self.epsilon = max(self.args.epsilon_end,
                            self.epsilon * self.args.epsilon_decay)

            # Target network update
            if episode % self.args.target_update == 0:
                self.target_A.load_state_dict(self.network_A.state_dict())
                self.target_B.load_state_dict(self.network_B.state_dict())

            # Logging
            if episode % 50 == 0:
                avg_reward = np.mean(rewards_log[-50:])
                avg_success = np.mean(success_log[-50:])
                print(f"[Episode {episode}] Avg Reward: {avg_reward:.2f}, "
                    f"Success Rate: {avg_success:.2f}, Epsilon: {self.epsilon:.3f}")

            # Save checkpoint
            if episode % self.args.save_freq == 0:
                ckpt_path = f"results/checkpoints/episode_{episode}.pth"
                torch.save({
                    "network_A": self.network_A.state_dict(),
                    "network_B": self.network_B.state_dict(),
                    "target_A": self.target_A.state_dict(),
                    "target_B": self.target_B.state_dict(),
                    "epsilon": self.epsilon
                }, ckpt_path)

        # Save final TorchScript models
        scripted_A = torch.jit.script(self.network_A)
        scripted_B = torch.jit.script(self.network_B)
        scripted_A.save("results/dqn_agentA.pt")
        scripted_B.save("results/dqn_agentB.pt")

        # Save training logs
        with open("results/logs/training_rewards.json", "w") as f:
            json.dump(rewards_log, f)
        with open("results/logs/training_success.json", "w") as f:
            json.dump(success_log, f)

        print("Training complete.")


    def evaluate(self, num_episodes: int = 10) -> Tuple[float, float]:

        self.network_A.eval()
        self.network_B.eval()

        rewards = []
        successes = []

        for _ in range(num_episodes):
            state_A, state_B = self.env.reset()
            done = False
            episode_reward = 0.0
            success = False

            while not done:
                action_A, comm_A = self.select_action(state_A, self.network_A, epsilon=0.0)
                action_B, comm_B = self.select_action(state_B, self.network_B, epsilon=0.0)

                (next_state_A, next_state_B), reward, done = self.env.step(action_A, action_B, comm_A, comm_B)

                state_A = next_state_A
                state_B = next_state_B
                episode_reward += reward

                if reward == 10.0:
                    success = True

            rewards.append(episode_reward)
            successes.append(int(success))

        mean_reward = float(np.mean(rewards))
        success_rate = float(np.mean(successes))

        return mean_reward, success_rate



def main():
    """
    Parse arguments and run training.
    """
    parser = argparse.ArgumentParser(description='Train Multi-Agent DQN')

    # Environment parameters
    parser.add_argument('--grid_size', type=int, nargs=2, default=[10, 10],
                       help='Grid dimensions')
    parser.add_argument('--max_steps', type=int, default=50,
                       help='Maximum steps per episode')

    # Training parameters
    parser.add_argument('--num_episodes', type=int, default=5000,
                       help='Number of training episodes')
    parser.add_argument('--batch_size', type=int, default=32,
                       help='Batch size for training')
    parser.add_argument('--lr', type=float, default=1e-3,
                       help='Learning rate')
    parser.add_argument('--gamma', type=float, default=0.99,
                       help='Discount factor')

    # Exploration parameters
    parser.add_argument('--epsilon_start', type=float, default=1.0,
                       help='Initial exploration rate')
    parser.add_argument('--epsilon_end', type=float, default=0.05,
                       help='Final exploration rate')
    parser.add_argument('--epsilon_decay', type=float, default=0.995,
                       help='Epsilon decay rate')

    # Network parameters
    parser.add_argument('--hidden_dim', type=int, default=64,
                       help='Hidden layer size')
    parser.add_argument('--target_update', type=int, default=100,
                       help='Target network update frequency')

    # Ablation study mode
    parser.add_argument('--mode', type=str, default='full',
                       choices=['independent', 'comm', 'full'],
                       help='Information mode: independent (mask comm+dist), '
                            'comm (mask dist only), full (no masking)')

    # Other parameters
    parser.add_argument('--seed', type=int, default=641,
                       help='Random seed')
    parser.add_argument('--save_freq', type=int, default=500,
                       help='Model save frequency')

    args = parser.parse_args()

    # Set random seeds
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    # Create environment
    env = MultiAgentEnv(grid_size=tuple(args.grid_size),
                        obs_window=3,
                        max_steps=args.max_steps,
                        seed=args.seed)

    # Create trainer
    trainer = MultiAgentTrainer(env, args)

    # Run training
    trainer.train()

    # Final evaluation
    mean_reward, success_rate = trainer.evaluate(num_episodes=100)
    print(f"\nFinal Evaluation — Reward: {mean_reward:.2f}, Success Rate: {success_rate:.2f}")


if __name__ == '__main__':
    main()