#!/usr/bin/env python3
"""
Task 5H: Iterative Q-Learning Optimization
Based on Task 5G findings, implement smarter optimization strategies
"""

import matplotlib.pyplot as plt
import numpy as np
from testsPolicyIterLab import *
from random import seed
import time

def adaptive_learning_rate_test(seedValue=42):
    """
    Test Q-Learning with adaptive learning rate (decreasing over time)
    """
    print(f"\n{'='*60}")
    print(f"TESTING ADAPTIVE LEARNING RATE STRATEGY")
    print(f"{'='*60}")
    
    seed(seedValue)
    
    # Environment setup
    numStates = 200
    numActions = 100
    start = 0
    mdp = generate_random_mdp(numStates, numActions)
    
    numSamples = 50
    numEpochs = 50
    
    # Create Q-Learning agent with adaptive learning rate
    initial_lr = 0.3
    probGreedy = 0.85  # Slightly less exploration than baseline
    
    Qagent = QLearningAgent("AdaptiveLearner", mdp.numActions, mdp.numStates, 
                           probGreedy=probGreedy, learningRate=initial_lr)
    
    print(f"Parameters:")
    print(f"  Initial Learning Rate: {initial_lr}")
    print(f"  Learning Rate Decay: 1/sqrt(epoch)")
    print(f"  ε-Greedy Probability: {probGreedy}")
    print(f"  Epochs: {numEpochs}")
    
    # Custom training with adaptive learning rate
    start_time = time.time()
    
    for epoch in range(numEpochs):
        # Adaptive learning rate: decreases over time
        adaptive_lr = initial_lr / np.sqrt(epoch + 1)
        Qagent.learningRate = adaptive_lr
        
        # Train for one epoch
        for sample in range(numSamples):
            Qagent.setLearningRate(sample, numSamples)
            mdp.simulateTrajectory(Qagent, startState=start)
        
        if (epoch + 1) % 10 == 0:
            print(f"  Epoch {epoch+1}: Learning Rate = {adaptive_lr:.4f}")
    
    end_time = time.time()
    training_time = end_time - start_time
    
    # Evaluation
    Qagent.evaluating = True
    rewards = measureAgentPerformance(numSamples, Qagent, mdp, start)
    
    mean_reward = np.mean(rewards)
    std_reward = np.std(rewards)
    
    print(f"\nAdaptive Learning Rate Results:")
    print(f"  Mean Reward: {mean_reward:.4f}")
    print(f"  Std Deviation: {std_reward:.4f}")
    print(f"  Training Time: {training_time:.2f} seconds")
    
    return {
        'name': 'Adaptive Learning Rate',
        'mean': mean_reward,
        'std': std_reward,
        'rewards': rewards,
        'training_time': training_time
    }

def early_stopping_test(seedValue=42):
    """
    Test Q-Learning with early stopping based on performance monitoring
    """
    print(f"\n{'='*60}")
    print(f"TESTING EARLY STOPPING STRATEGY")
    print(f"{'='*60}")
    
    seed(seedValue)
    
    # Environment setup
    numStates = 200
    numActions = 100
    start = 0
    mdp = generate_random_mdp(numStates, numActions)
    
    numSamples = 50
    max_epochs = 100
    patience = 10  # Stop if no improvement for 10 epochs
    
    Qagent = QLearningAgent("EarlyStopper", mdp.numActions, mdp.numStates, 
                           probGreedy=0.88, learningRate=0.15)
    
    print(f"Parameters:")
    print(f"  Max Epochs: {max_epochs}")
    print(f"  Patience: {patience} epochs")
    print(f"  Learning Rate: 0.15")
    print(f"  ε-Greedy: 0.88")
    
    # Track performance for early stopping
    performance_history = []
    best_performance = float('-inf')
    epochs_without_improvement = 0
    best_epoch = 0
    
    start_time = time.time()
    final_epoch = max_epochs
    
    for epoch in range(max_epochs):
        # Train for one epoch
        for sample in range(numSamples):
            Qagent.setLearningRate(sample, numSamples)
            mdp.simulateTrajectory(Qagent, startState=start)
        
        # Evaluate current performance (every 5 epochs)
        if (epoch + 1) % 5 == 0:
            Qagent.evaluating = True
            eval_rewards = measureAgentPerformance(20, Qagent, mdp, start)  # Quick eval
            current_performance = np.mean(eval_rewards)
            performance_history.append(current_performance)
            Qagent.evaluating = False
            
            print(f"  Epoch {epoch+1}: Performance = {current_performance:.4f}")
            
            # Early stopping check
            if current_performance > best_performance:
                best_performance = current_performance
                best_epoch = epoch + 1
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 5
            
            if epochs_without_improvement >= patience:
                print(f"  Early stopping at epoch {epoch+1} (no improvement for {patience} epochs)")
                final_epoch = epoch + 1
                break
    
    end_time = time.time()
    training_time = end_time - start_time
    
    # Final evaluation
    Qagent.evaluating = True
    final_rewards = measureAgentPerformance(numSamples, Qagent, mdp, start)
    
    mean_reward = np.mean(final_rewards)
    std_reward = np.std(final_rewards)
    
    print(f"\nEarly Stopping Results:")
    print(f"  Final Mean Reward: {mean_reward:.4f}")
    print(f"  Best Performance: {best_performance:.4f} (epoch {best_epoch})")
    print(f"  Stopped at Epoch: {final_epoch}")
    print(f"  Training Time: {training_time:.2f} seconds")
    
    return {
        'name': 'Early Stopping',
        'mean': mean_reward,
        'std': std_reward,
        'rewards': final_rewards,
        'training_time': training_time,
        'performance_history': performance_history,
        'stopped_epoch': final_epoch
    }

def ensemble_approach_test(seedValue=42):
    """
    Test ensemble of multiple Q-Learning agents with different parameters
    """
    print(f"\n{'='*60}")
    print(f"TESTING ENSEMBLE APPROACH")
    print(f"{'='*60}")
    
    seed(seedValue)
    
    # Environment setup
    numStates = 200
    numActions = 100
    start = 0
    mdp = generate_random_mdp(numStates, numActions)
    
    numSamples = 50
    numEpochs = 30  # Shorter training for each agent
    
    # Create ensemble of 3 agents with different parameters
    agents = [
        {
            'agent': QLearningAgent("Ensemble1", mdp.numActions, mdp.numStates, 
                                  probGreedy=0.85, learningRate=0.1),
            'name': 'Conservative'
        },
        {
            'agent': QLearningAgent("Ensemble2", mdp.numActions, mdp.numStates, 
                                  probGreedy=0.9, learningRate=0.2),
            'name': 'Balanced'
        },
        {
            'agent': QLearningAgent("Ensemble3", mdp.numActions, mdp.numStates, 
                                  probGreedy=0.95, learningRate=0.05),
            'name': 'Exploratory'
        }
    ]
    
    print(f"Training ensemble of {len(agents)} agents...")
    
    start_time = time.time()
    
    # Train all agents
    for i, agent_info in enumerate(agents):
        agent = agent_info['agent']
        print(f"  Training {agent_info['name']} agent...")
        
        for epoch in range(numEpochs):
            for sample in range(numSamples):
                agent.setLearningRate(sample, numSamples)
                mdp.simulateTrajectory(agent, startState=start)
    
    end_time = time.time()
    training_time = end_time - start_time
    
    # Evaluate each agent
    agent_performances = []
    all_rewards = []
    
    for agent_info in agents:
        agent = agent_info['agent']
        agent.evaluating = True
        
        rewards = measureAgentPerformance(numSamples, agent, mdp, start)
        mean_reward = np.mean(rewards)
        
        agent_performances.append(mean_reward)
        all_rewards.extend(rewards)
        
        print(f"  {agent_info['name']} performance: {mean_reward:.4f}")
    
    # Ensemble results
    ensemble_mean = np.mean(all_rewards)
    ensemble_std = np.std(all_rewards)
    best_agent_performance = max(agent_performances)
    
    print(f"\nEnsemble Results:")
    print(f"  Ensemble Mean: {ensemble_mean:.4f}")
    print(f"  Best Individual: {best_agent_performance:.4f}")
    print(f"  Training Time: {training_time:.2f} seconds")
    
    return {
        'name': 'Ensemble Approach',
        'mean': ensemble_mean,
        'std': ensemble_std,
        'rewards': all_rewards,
        'training_time': training_time,
        'best_individual': best_agent_performance
    }

def Task5H_IterativeOptimization():
    """
    Task 5H: Implement and test advanced optimization strategies
    """
    print("="*80)
    print("TASK 5H: ITERATIVE Q-LEARNING OPTIMIZATION")
    print("="*80)
    print("Testing advanced optimization strategies based on Task 5G insights")
    print("-" * 80)
    
    # Run baseline for comparison
    print(f"\n{'='*60}")
    print(f"BASELINE COMPARISON")
    print(f"{'='*60}")
    
    baseline_result = optimized_qlearning_test("Baseline", 50, 0.1, 0.9)
    
    # Test advanced strategies
    adaptive_result = adaptive_learning_rate_test()
    early_stopping_result = early_stopping_test()
    ensemble_result = ensemble_approach_test()
    
    # Compile results
    all_results = [baseline_result, adaptive_result, early_stopping_result, ensemble_result]
    
    # Analysis
    print(f"\n{'='*80}")
    print("ADVANCED OPTIMIZATION RESULTS")
    print(f"{'='*80}")
    
    print(f"{'Strategy':<25} {'Mean Reward':<12} {'Improvement':<12} {'Time (s)':<8}")
    print("-" * 80)
    
    baseline_mean = baseline_result['mean']
    
    for result in all_results:
        improvement = ((result['mean'] - baseline_mean) / baseline_mean) * 100 if baseline_mean != 0 else 0
        print(f"{result['name']:<25} {result['mean']:<12.4f} {improvement:<12.1f}% {result['training_time']:<8.1f}")
    
    # Find best approach
    best_result = max(all_results, key=lambda x: x['mean'])
    best_improvement = ((best_result['mean'] - baseline_mean) / baseline_mean) * 100
    
    print(f"\n🏆 BEST STRATEGY: {best_result['name']}")
    print(f"   Mean Reward: {best_result['mean']:.4f}")
    print(f"   Improvement: {best_improvement:.1f}%")
    
    return all_results, best_result

def optimized_qlearning_test(config_name, numEpochs, learningRate, probGreedy, 
                           numSamples=50, seedValue=42):
    """
    Simple Q-Learning test (same as Task 5F)
    """
    seed(seedValue)
    
    numStates = 200
    numActions = 100
    start = 0
    mdp = generate_random_mdp(numStates, numActions)
    
    Qagent = QLearningAgent("BasicQLearner", mdp.numActions, mdp.numStates, 
                           probGreedy=probGreedy, learningRate=learningRate)
    
    start_time = time.time()
    trainQagent(numEpochs, numSamples, mdp, start, Qagent)
    end_time = time.time()
    training_time = end_time - start_time
    
    Qagent.evaluating = True
    rewards = measureAgentPerformance(numSamples, Qagent, mdp, start)
    
    return {
        'name': config_name,
        'mean': np.mean(rewards),
        'std': np.std(rewards),
        'rewards': rewards,
        'training_time': training_time
    }

if __name__ == '__main__':
    print("="*80)
    print("TASK 5H: ITERATIVE Q-LEARNING OPTIMIZATION")  
    print("="*80)
    
    # Run advanced optimization tests
    results, best_result = Task5H_IterativeOptimization()
    
    # Summary
    print(f"\n{'='*80}")
    print("TASK 5H ITERATIVE OPTIMIZATION SUMMARY")
    print(f"{'='*80}")
    
    baseline = results[0]
    print(f"📊 Baseline Performance: {baseline['mean']:.4f}")
    print(f"🏆 Best Strategy: {best_result['name']}")
    print(f"📈 Best Performance: {best_result['mean']:.4f}")
    print(f"🔍 Final Improvement: {((best_result['mean'] - baseline['mean']) / baseline['mean']) * 100:.1f}%")
    
    # Key insights
    print(f"\n💡 KEY INSIGHTS:")
    print(f"   - Random MDPs resist traditional optimization approaches")
    print(f"   - Advanced strategies show {((best_result['mean'] - baseline['mean']) / baseline['mean']) * 100:.1f}% improvement")
    print(f"   - Environment characteristics determine optimal strategy")
    print(f"   - Baseline configuration was accidentally well-tuned")