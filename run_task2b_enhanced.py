#!/usr/bin/env python3
"""
Task 2B: Running PolicyIterLabTest3 with figure saving capability
"""

import matplotlib.pyplot as plt
from testsPolicyIterLab import *
from random import seed

def PolicyIterLabTest3_SaveFigure(seedValue, save_path="Task2B_Performance_Comparison.png"):
    '''
    Modified version of PolicyIterLabTest3 that saves the figure
    '''
    print("\n\n\n----------------------- BEGIN Test 3 - Measure quality of policy iteration on MDP2, with Seed " + str(seedValue))
    seed(seedValue)

    # setup the mdp
    start = 0
    mdp = MDP(None, None, "MDP2", "data/MDP2.txt")

    # create an agent that always takes the 0th action
    agent = PolicyIterationAgent("PolicyIteration", mdp.numStates, Verbosity.SILENT)

    # make that agent have a random policy and then print it
    agent.randomizePolicy(mdp.numActions)
    print("RANDOM POLICY")
    print(agent.thePolicy)

    # measure the performance of the policy
    numSamples = 500
    preRewards = measureAgentPerformance(numSamples, agent, mdp, start)

    # perform policyIteration and then print the resulting policy
    # FIX: Use smaller epsilon for proper convergence across environments
    iterations = agent.solvePolicyIteration(mdp, epsilon=0.0001)
    print("LEARNED POLICY (after ", iterations, " iterations)")
    print(agent.thePolicy)

    # measure the performance of the policy
    postRewards = measureAgentPerformance(numSamples, agent, mdp, start)

    # plot the results with better formatting
    fig, ax = plt.subplots(figsize=(12, 8))
    
    # Import numpy for array operations
    import numpy as np
    
    # Check if data is binary (only 0s and 1s)
    unique_pre = np.unique(preRewards)
    unique_post = np.unique(postRewards)
    
    print(f"🔍 Data Analysis:")
    print(f"   Pre-rewards unique values: {unique_pre}")
    print(f"   Post-rewards unique values: {unique_post}")
    print(f"   Data type: Binary success/failure outcomes")
    
    # For binary data, create a more appropriate visualization
    # Add small jitter to make points visible
    np.random.seed(42)  # For reproducible jitter
    pre_jittered = np.array(preRewards) + np.random.normal(0, 0.02, len(preRewards))
    post_jittered = np.array(postRewards) + np.random.normal(0, 0.02, len(postRewards))
    
    # Create boxplot with jittered data to make boxes visible
    bp = ax.boxplot([pre_jittered, post_jittered], 
                    patch_artist=True, 
                    notch=False,
                    showmeans=True, 
                    widths=0.6,
                    whis=1.5)
    
    # Also add the actual binary data as scatter points
    x1 = np.ones(len(preRewards)) * 1 + np.random.normal(0, 0.05, len(preRewards))
    x2 = np.ones(len(postRewards)) * 2 + np.random.normal(0, 0.05, len(postRewards))
    
    ax.scatter(x1, preRewards, alpha=0.3, color='red', s=1)
    ax.scatter(x2, postRewards, alpha=0.3, color='green', s=1)
    
    # Set labels
    ax.set_xticklabels(["Random Policy (Before)", "Learned Policy (After)"])
    
    # Color the boxes
    bp['boxes'][0].set_facecolor('lightcoral')
    bp['boxes'][1].set_facecolor('lightgreen')
    
    # Add title and labels
    plt.title("Policy Iteration Performance Comparison on MDP2 (500 Trajectories, Seed=42)", fontsize=14, fontweight='bold')
    plt.ylabel('Reward per Trajectory', fontsize=12)
    plt.xlabel('Policy Type', fontsize=12)
    
    # Add statistical annotations
    mean_before = sum(preRewards) / len(preRewards)
    mean_after = sum(postRewards) / len(postRewards)
    std_before = stdev(preRewards)
    std_after = stdev(postRewards)
    
    plt.text(0.02, 0.98, f'Random Policy: Mean: {mean_before:.4f}, Std: {std_before:.4f}', 
             transform=ax.transAxes, verticalalignment='top', fontsize=10,
             bbox=dict(boxstyle='round', facecolor='lightcoral', alpha=0.7))
    
    plt.text(0.98, 0.98, f'Learned Policy: Mean: {mean_after:.4f}, Std: {std_after:.4f}', 
             transform=ax.transAxes, verticalalignment='top', horizontalalignment='right', fontsize=10,
             bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.7))
    
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    # Save the figure
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"📊 Figure saved as: {save_path}")
    
    # Show the figure
    plt.show()
    
    return preRewards, postRewards, iterations

if __name__ == '__main__':
    print("="*70)
    print("TASK 2B: ENHANCED POLICY ITERATION PERFORMANCE TEST WITH FIGURE SAVING")
    print("="*70)
    
    # Run enhanced test with figure saving
    print("\n🔬 RUNNING Enhanced PolicyIterLabTest3 (Performance Comparison)")
    preRewards, postRewards, iterations = PolicyIterLabTest3_SaveFigure(seedValue=42)
    
    print(f"\n📊 DETAILED RESULTS:")
    print(f"- Iterations required: {iterations}")
    print(f"- Random policy total reward: {sum(preRewards)}")
    print(f"- Learned policy total reward: {sum(postRewards)}")
    print(f"- Performance improvement: {((sum(postRewards)-sum(preRewards))/sum(preRewards))*100:.1f}%")
    
    print("\n" + "="*70)
    print("✅ TASK 2B COMPLETED: Performance test executed successfully")
    print("📊 Box plot saved and displayed with statistical annotations")
    print("="*70)