"""
Training script for Value Iteration and Q-Iteration.
"""

import numpy as np
import argparse
import json
import os
from environment import GridWorldEnv
from value_iteration import ValueIteration
from q_iteration import QIteration


def main():
    """
    Run both algorithms and save results.
    """
    parser = argparse.ArgumentParser(description='Train RL algorithms on GridWorld')
    parser.add_argument('--seed', type=int, default=641, help='Random seed')
    parser.add_argument('--gamma', type=float, default=0.95, help='Discount factor')
    parser.add_argument('--epsilon', type=float, default=1e-4, help='Convergence threshold')
    parser.add_argument('--max_iter', type=int, default=1000, help='Maximum iterations')
    args = parser.parse_args()

    # Create results directory
    os.makedirs('results', exist_ok=True)
    os.makedirs('results/visualizations', exist_ok=True)

    # Initialize environment
    print("Initializing environment...")
    env = GridWorldEnv(seed=args.seed)

    # Value Iteration
    print("\nRunning Value Iteration...")
    vi = ValueIteration(env, gamma=args.gamma, epsilon=args.epsilon)

    values_vi, it_vi, vi_history = vi.solve(max_iterations=args.max_iter)
    policy_vi = vi.extract_policy(values_vi)

    # Save Value iteration results
    np.save("results/value_iteration_values.npy", values_vi)
    np.save("results/value_iteration_policy.npy", policy_vi)
    np.save("results/vi_history.npy", np.array(vi_history))

    print(f"Value Iteration converged in {it_vi} iterations.")

    # Q-Iteration
    print("\nRunning Q-Iteration...")
    qi = QIteration(env, gamma=args.gamma, epsilon=args.epsilon)

    q_values, it_qi, qi_history = qi.solve(max_iterations=args.max_iter)
    values_qi = qi.extract_values(q_values)
    policy_qi = qi.extract_policy(q_values)

    # Save Q-iteration results
    np.save("results/q_iteration_qvalues.npy", q_values)
    np.save("results/q_iteration_values.npy", values_qi)
    np.save("results/q_iteration_policy.npy", policy_qi)
    np.save("results/qi_history.npy", np.array(qi_history))

    print(f"Q-Iteration converged in {it_qi} iterations.")

    # Comparison / Summary
    comparison = {
        "value_iteration_iterations": int(it_vi),
        "q_iteration_iterations": int(it_qi),
        "policy_match": bool(np.array_equal(policy_vi, policy_qi)),
    }

    print("\nComparison of Value Iteration and Q-Iteration")
    print("---------------------------------------------------")
    print(json.dumps(comparison, indent=4))

    with open("results/comparison.json", "w") as f:
        json.dump(comparison, f, indent=4)

    print("\nTraining complete. Results saved in /results")


if __name__ == '__main__':
    main()