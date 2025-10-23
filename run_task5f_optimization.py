#!/usr/bin/env python3
"""
Task 5F: Parameter Optimization for Q-Learning on Random MDP
This script tests different parameter configurations to improve Q-Learning performance
"""

import matplotlib.pyplot as plt
import numpy as np
from testsPolicyIterLab import *
from random import seed
import time

def optimized_qlearning_test(config_name, numEpochs, learningRate, probGreedy, 
                           numSamples=50, seedValue=42):
    """
    Test Q-Learning with specific parameter configuration
    """
    print(f"\n{'='*60}")
    print(f"TESTING CONFIGURATION: {config_name}")
    print(f"{'='*60}")
    print(f"Parameters:")
    print(f"  Epochs: {numEpochs}")
    print(f"  Learning Rate: {learningRate}")
    print(f"  ε-Greedy Probability: {probGreedy}")
    print(f"  Samples: {numSamples}")
    
    seed(seedValue)
    
    # Environment setup
    numStates = 200
    numActions = 100
    start = 0
    mdp = generate_random_mdp(numStates, numActions)
    
    # Create Q-Learning agent
    Qagent = QLearningAgent("BasicQLearner", mdp.numActions, mdp.numStates, 
                           probGreedy=probGreedy, learningRate=learningRate)
    
    # Training
    start_time = time.time()
    trainQagent(numEpochs, numSamples, mdp, start, Qagent)
    end_time = time.time()
    training_time = end_time - start_time
    
    # Evaluation
    Qagent.evaluating = True
    rewards = measureAgentPerformance(numSamples, Qagent, mdp, start)
    
    # Calculate metrics
    mean_reward = np.mean(rewards)
    std_reward = np.std(rewards)
    median_reward = np.median(rewards)
    
    # Calculate total updates
    avg_trajectory_length = 20  # Estimated
    total_updates = numEpochs * numSamples * avg_trajectory_length
    
    print(f"\nResults:")
    print(f"  Mean Reward: {mean_reward:.4f}")
    print(f"  Std Deviation: {std_reward:.4f}")
    print(f"  Median Reward: {median_reward:.4f}")
    print(f"  Min/Max: {np.min(rewards):.4f} / {np.max(rewards):.4f}")
    print(f"  Training Time: {training_time:.2f} seconds")
    print(f"  Total Updates: {total_updates:,}")
    print(f"  Updates per Entry: {total_updates/20000:.1f}")
    
    return {
        'config_name': config_name,
        'mean': mean_reward,
        'std': std_reward,
        'median': median_reward,
        'min': np.min(rewards),
        'max': np.max(rewards),
        'rewards': rewards,
        'training_time': training_time,
        'total_updates': total_updates,
        'epochs': numEpochs,
        'learning_rate': learningRate,
        'prob_greedy': probGreedy
    }

def Task5F_ParameterOptimization():
    """
    Task 5F: Test multiple parameter configurations to find better Q-Learning performance
    """
    print("="*80)
    print("TASK 5F: Q-LEARNING PARAMETER OPTIMIZATION")
    print("="*80)
    print("Testing different configurations to improve Q-Learning performance")
    print("-" * 80)
    
    # Baseline (current poor performance)
    baseline_config = {
        'name': 'Baseline (Current)',
        'epochs': 50,
        'learning_rate': 0.1,
        'prob_greedy': 0.9
    }
    
    # Optimization configurations
    optimization_configs = [
        {
            'name': 'More Training',
            'epochs': 200,          # 4x more epochs
            'learning_rate': 0.1,
            'prob_greedy': 0.9
        },
        {
            'name': 'Better Exploration',
            'epochs': 50,
            'learning_rate': 0.1,
            'prob_greedy': 0.95     # More exploration
        },
        {
            'name': 'Higher Learning Rate',
            'epochs': 50,
            'learning_rate': 0.3,   # Faster learning
            'prob_greedy': 0.9
        },
        {
            'name': 'Combined Optimization',
            'epochs': 150,          # More training
            'learning_rate': 0.2,   # Higher learning rate
            'prob_greedy': 0.95     # Better exploration
        },
        {
            'name': 'Aggressive Training',
            'epochs': 300,          # Lots of training
            'learning_rate': 0.15,  # Moderate learning rate
            'prob_greedy': 0.98     # Very high exploration
        }
    ]
    
    # Test all configurations
    all_configs = [baseline_config] + optimization_configs
    results = []
    
    for config in all_configs:
        result = optimized_qlearning_test(
            config['name'],
            config['epochs'],
            config['learning_rate'],
            config['prob_greedy']
        )
        results.append(result)
    
    # Analysis and comparison
    print(f"\n{'='*80}")
    print("OPTIMIZATION RESULTS COMPARISON")
    print(f"{'='*80}")
    
    print(f"{'Configuration':<20} {'Mean Reward':<12} {'Improvement':<12} {'Updates':<10} {'Time (s)':<8}")
    print("-" * 80)
    
    baseline_mean = results[0]['mean']
    
    for result in results:
        improvement = ((result['mean'] - baseline_mean) / baseline_mean) * 100 if baseline_mean != 0 else 0
        print(f"{result['config_name']:<20} {result['mean']:<12.4f} {improvement:<12.1f}% {result['total_updates']:<10,} {result['training_time']:<8.1f}")
    
    # Find best configuration
    best_result = max(results[1:], key=lambda x: x['mean'])  # Exclude baseline
    best_improvement = ((best_result['mean'] - baseline_mean) / baseline_mean) * 100
    
    print(f"\n🏆 BEST CONFIGURATION: {best_result['config_name']}")
    print(f"   Mean Reward: {best_result['mean']:.4f}")
    print(f"   Improvement over Baseline: {best_improvement:.1f}%")
    print(f"   Parameters: {best_result['epochs']} epochs, α={best_result['learning_rate']}, ε={best_result['prob_greedy']}")
    
    return results, best_result

def create_optimization_chart(results, save_path="Task5F_Parameter_Optimization.png"):
    """
    Create visualization comparing different optimization configurations
    """
    print(f"\n📊 Creating optimization comparison chart...")
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 8))
    
    # Extract data
    config_names = [r['config_name'] for r in results]
    means = [r['mean'] for r in results]
    stds = [r['std'] for r in results]
    
    # Chart 1: Mean Performance Comparison
    colors = ['red' if i == 0 else 'green' for i in range(len(results))]
    bars = ax1.bar(range(len(config_names)), means, yerr=stds, 
                   color=colors, alpha=0.7, capsize=5)
    
    ax1.set_title('Q-Learning Performance: Parameter Optimization Results', 
                  fontsize=14, fontweight='bold')
    ax1.set_ylabel('Mean Reward', fontsize=12)
    ax1.set_xlabel('Configuration', fontsize=12)
    ax1.set_xticks(range(len(config_names)))
    ax1.set_xticklabels(config_names, rotation=45, ha='right')
    ax1.grid(True, alpha=0.3)
    
    # Add value labels on bars
    for bar, mean, std in zip(bars, means, stds):
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height + std,
                f'{mean:.2f}', ha='center', va='bottom', fontweight='bold')
    
    # Chart 2: Improvement over Baseline
    baseline_mean = means[0]
    improvements = [((m - baseline_mean) / baseline_mean) * 100 for m in means]
    improvements[0] = 0  # Baseline is 0% improvement
    
    bars2 = ax2.bar(range(len(config_names)), improvements, 
                    color=['gray'] + ['blue']*len(improvements[1:]), alpha=0.7)
    
    ax2.set_title('Improvement over Baseline Configuration', 
                  fontsize=14, fontweight='bold')
    ax2.set_ylabel('Improvement (%)', fontsize=12)
    ax2.set_xlabel('Configuration', fontsize=12)
    ax2.set_xticks(range(len(config_names)))
    ax2.set_xticklabels(config_names, rotation=45, ha='right')
    ax2.grid(True, alpha=0.3)
    ax2.axhline(y=0, color='red', linestyle='--', alpha=0.7)
    
    # Add value labels
    for bar, improvement in zip(bars2, improvements):
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height + (5 if height >= 0 else -15),
                f'{improvement:.1f}%', ha='center', va='bottom' if height >= 0 else 'top',
                fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Chart saved: {save_path}")
    plt.show()

if __name__ == '__main__':
    print("="*80)
    print("TASK 5F: Q-LEARNING PARAMETER OPTIMIZATION")
    print("="*80)
    
    # Run optimization tests
    results, best_result = Task5F_ParameterOptimization()
    
    # Create visualization
    create_optimization_chart(results)
    
    # Summary
    print(f"\n{'='*80}")
    print("TASK 5F PARAMETER OPTIMIZATION SUMMARY")
    print(f"{'='*80}")
    
    baseline = results[0]
    print(f"📊 Baseline Performance: {baseline['mean']:.4f}")
    print(f"🏆 Best Performance: {best_result['mean']:.4f}")
    print(f"📈 Maximum Improvement: {((best_result['mean'] - baseline['mean']) / baseline['mean']) * 100:.1f}%")
    print(f"⚙️ Best Configuration: {best_result['epochs']} epochs, α={best_result['learning_rate']}, ε={best_result['prob_greedy']}")
    print(f"📊 Figure Saved: Task5F_Parameter_Optimization.png")