"""
BCSE432E - Reinforcement Learning
LAB-1: Random and Epsilon Greedy Algorithm for Multi-Armed Bandit (MAB)

Student Name: SHREYAS KUMAR
Registration No: 23BAI1008
Date: 15th December 2025
GitHub: @shkshreyas

Objective:
----------
Implement and compare Random Selection and Epsilon-Greedy algorithms to solve
the Multi-Armed Bandit (MAB) problem in the context of ad selection.

Problem Statement:
-----------------
You have two ads (A and B) to show to users. The goal is to maximize clicks
(rewards) by selecting the ad with the highest Click-Through Rate (CTR).
However, the actual CTRs are unknown initially and must be learned through
exploration and exploitation.

Key Concepts:
------------
- CTR (Click-Through Rate): Ratio of clicks to impressions
- Regret: Difference between optimal reward and actual reward
- Exploration: Trying different ads to learn their CTRs
- Exploitation: Using the knowledge to select the best ad
"""

import numpy as np
import pandas as pd
from scipy.stats import bernoulli
import matplotlib.pyplot as plt

# Set random seed for reproducibility
np.random.seed(42)

# ============================================================================
# CONFIGURATION
# ============================================================================

# Define the two ads
ads = ['A', 'B']

# Actual CTR values (known for simulation, unknown to algorithms)
ACTUAL_CTR = {'A': 0.28, 'B': 0.65}

# Number of trials (ad impressions)
N_TRIALS = 1000

print("="*70)
print("LAB-1: MULTI-ARMED BANDIT - RANDOM & EPSILON-GREEDY ALGORITHMS")
print("="*70)
print(f"\nSetup:")
print(f"  - Number of Ads: {len(ads)} (Ad A, Ad B)")
print(f"  - Actual CTR of Ad A: {ACTUAL_CTR['A']}")
print(f"  - Actual CTR of Ad B: {ACTUAL_CTR['B']}")
print(f"  - Number of Trials: {N_TRIALS}")
print(f"  - Optimal Strategy: Always show Ad B (higher CTR)")
print("="*70)


# ============================================================================
# ALGORITHM 1: RANDOM SELECTION
# ============================================================================

def random_selection_algorithm(n_trials):
    """
    Random Selection Algorithm
    
    Strategy:
    ---------
    Randomly select an ad with equal probability (50%-50%) at each trial.
    This serves as the baseline for comparison.
    
    Characteristics:
    ---------------
    - No learning from past trials
    - Each ad shown approximately 50% of the time
    - Regret accumulates linearly over time
    - Simple but inefficient
    
    Parameters:
    ----------
    n_trials : int
        Number of ad impressions to simulate
    
    Returns:
    -------
    dict : Dictionary containing performance metrics
    """
    
    print("\n" + "="*70)
    print("ALGORITHM 1: RANDOM SELECTION")
    print("="*70)
    
    # Initialize tracking variables
    regret = 0                  # Cumulative regret
    total_reward = 0            # Total clicks received
    regret_list = []            # Regret at each trial
    ctr_estimates = {'A': [], 'B': []}  # Estimated CTR over time
    chosen_ads = []             # List of ads chosen at each trial
    
    # Track impressions and clicks for each ad
    impressions = {'A': 0, 'B': 0}
    clicks = {'A': 0, 'B': 0}
    
    # Main loop: Run trials
    for trial in range(n_trials):
        # Step 1: Randomly select an ad (50-50 probability)
        selected_ad = np.random.choice(ads, p=[0.5, 0.5])
        chosen_ads.append(selected_ad)
        
        # Step 2: Show ad (increment impression count)
        impressions[selected_ad] += 1
        
        # Step 3: Simulate user click using actual CTR
        # bernoulli.rvs(p) returns 1 with probability p, 0 otherwise
        did_click = bernoulli.rvs(ACTUAL_CTR[selected_ad])
        
        # Step 4: Update click count if user clicked
        if did_click:
            clicks[selected_ad] += 1
        
        # Step 5: Calculate current CTR estimates for both ads
        ctr_a = clicks['A'] / impressions['A'] if impressions['A'] > 0 else 0
        ctr_b = clicks['B'] / impressions['B'] if impressions['B'] > 0 else 0
        
        ctr_estimates['A'].append(ctr_a)
        ctr_estimates['B'].append(ctr_b)
        
        # Step 6: Calculate regret for this trial
        # Regret = (Best possible CTR) - (CTR of selected ad)
        optimal_ctr = max(ACTUAL_CTR.values())  # 0.65 (Ad B)
        trial_regret = optimal_ctr - ACTUAL_CTR[selected_ad]
        regret += trial_regret
        regret_list.append(regret)
        
        # Step 7: Update total reward
        total_reward += did_click
    
    # Print results
    print(f"\nResults after {n_trials} trials:")
    print(f"  Total Clicks (Reward): {total_reward}")
    print(f"  Total Regret: {regret:.2f}")
    print(f"  Ad A shown: {impressions['A']} times ({impressions['A']/n_trials*100:.1f}%)")
    print(f"  Ad B shown: {impressions['B']} times ({impressions['B']/n_trials*100:.1f}%)")
    print(f"  Final CTR Estimate - Ad A: {ctr_estimates['A'][-1]:.3f}")
    print(f"  Final CTR Estimate - Ad B: {ctr_estimates['B'][-1]:.3f}")
    
    # Return results for comparison
    return {
        'name': 'Random Selection',
        'reward': total_reward,
        'regret': regret,
        'regret_list': regret_list,
        'chosen_ads': chosen_ads,
        'impressions': impressions,
        'clicks': clicks,
        'ctr_estimates': ctr_estimates
    }


# ============================================================================
# ALGORITHM 2: EPSILON-GREEDY
# ============================================================================

def epsilon_greedy_algorithm(n_trials, epsilon=0.05, n_init=100):
    """
    Epsilon-Greedy Algorithm
    
    Strategy:
    ---------
    1. Initial Exploration: Run n_init trials with random selection
    2. Choose Winner: Select ad with highest CTR from exploration
    3. Exploitation: Show winning ad (1-ε)% of time, random ad ε% of time
    
    Characteristics:
    ---------------
    - Learns from initial exploration phase
    - Balances exploration and exploitation using epsilon parameter
    - Higher epsilon = more exploration
    - Lower epsilon = more exploitation
    
    Parameters:
    ----------
    n_trials : int
        Number of ad impressions to simulate
    epsilon : float
        Exploration rate (0.05 = 5% exploration, 95% exploitation)
    n_init : int
        Number of initial random trials before selecting winner
    
    Returns:
    -------
    dict : Dictionary containing performance metrics
    """
    
    print("\n" + "="*70)
    print("ALGORITHM 2: EPSILON-GREEDY")
    print("="*70)
    print(f"Parameters: ε = {epsilon}, Initial trials = {n_init}")
    
    # ========================================================================
    # PHASE 1: INITIAL EXPLORATION
    # ========================================================================
    print(f"\nPhase 1: Initial Exploration ({n_init} trials)")
    
    impressions = {'A': 0, 'B': 0}
    clicks = {'A': 0, 'B': 0}
    
    # Run initial random trials
    for trial in range(n_init):
        selected_ad = np.random.choice(ads, p=[0.5, 0.5])
        impressions[selected_ad] += 1
        did_click = bernoulli.rvs(ACTUAL_CTR[selected_ad])
        if did_click:
            clicks[selected_ad] += 1
    
    # Calculate CTR for both ads after exploration
    ctr_a = clicks['A'] / impressions['A']
    ctr_b = clicks['B'] / impressions['B']
    
    # Select the winning ad (ad with higher estimated CTR)
    win_index = np.argmax([ctr_a, ctr_b])
    winning_ad = ads[win_index]
    
    print(f"  Ad A: {impressions['A']} impressions, {clicks['A']} clicks, CTR = {ctr_a:.3f}")
    print(f"  Ad B: {impressions['B']} impressions, {clicks['B']} clicks, CTR = {ctr_b:.3f}")
    print(f"  Winner: Ad {winning_ad} (Estimated CTR: {max(ctr_a, ctr_b):.3f})")
    print(f"  Actual CTR of winner: {ACTUAL_CTR[winning_ad]}")
    
    # ========================================================================
    # PHASE 2: EXPLOITATION WITH EPSILON-GREEDY
    # ========================================================================
    print(f"\nPhase 2: Exploitation with ε-Greedy")
    print(f"  Winning ad will be shown {(1-epsilon)*100:.1f}% of time")
    print(f"  Random exploration will occur {epsilon*100:.1f}% of time")
    
    # Reset tracking variables for main phase
    regret = 0
    total_reward = 0
    regret_list = []
    ctr_estimates = {'A': [], 'B': []}
    chosen_ads = []
    
    impressions = {'A': 0, 'B': 0}
    clicks = {'A': 0, 'B': 0}
    
    # Set selection probabilities
    # Winner gets (1-ε) probability, loser gets ε probability
    probabilities = [epsilon, epsilon]
    probabilities[win_index] = 1 - epsilon
    
    # Main loop: Run trials with ε-greedy strategy
    for trial in range(n_trials):
        # Step 1: Select ad based on ε-greedy probabilities
        selected_ad = np.random.choice(ads, p=probabilities)
        chosen_ads.append(selected_ad)
        
        # Step 2: Show ad (increment impression count)
        impressions[selected_ad] += 1
        
        # Step 3: Simulate user click
        did_click = bernoulli.rvs(ACTUAL_CTR[selected_ad])
        
        # Step 4: Update click count
        if did_click:
            clicks[selected_ad] += 1
        
        # Step 5: Calculate current CTR estimates
        ctr_a = clicks['A'] / impressions['A'] if impressions['A'] > 0 else 0
        ctr_b = clicks['B'] / impressions['B'] if impressions['B'] > 0 else 0
        
        ctr_estimates['A'].append(ctr_a)
        ctr_estimates['B'].append(ctr_b)
        
        # Step 6: Calculate regret
        optimal_ctr = max(ACTUAL_CTR.values())
        trial_regret = optimal_ctr - ACTUAL_CTR[selected_ad]
        regret += trial_regret
        regret_list.append(regret)
        
        # Step 7: Update total reward
        total_reward += did_click
    
    # Print results
    print(f"\nResults after {n_trials} trials:")
    print(f"  Total Clicks (Reward): {total_reward}")
    print(f"  Total Regret: {regret:.2f}")
    print(f"  Ad A shown: {impressions['A']} times ({impressions['A']/n_trials*100:.1f}%)")
    print(f"  Ad B shown: {impressions['B']} times ({impressions['B']/n_trials*100:.1f}%)")
    print(f"  Final CTR Estimate - Ad A: {ctr_estimates['A'][-1]:.3f}")
    print(f"  Final CTR Estimate - Ad B: {ctr_estimates['B'][-1]:.3f}")
    
    # Return results for comparison
    return {
        'name': 'Epsilon-Greedy',
        'reward': total_reward,
        'regret': regret,
        'regret_list': regret_list,
        'chosen_ads': chosen_ads,
        'impressions': impressions,
        'clicks': clicks,
        'ctr_estimates': ctr_estimates
    }


# ============================================================================
# VISUALIZATION AND COMPARISON
# ============================================================================

def visualize_and_compare(random_results, epsilon_results):
    """
    Create comprehensive visualizations comparing the two algorithms
    
    Parameters:
    ----------
    random_results : dict
        Results from Random Selection algorithm
    epsilon_results : dict
        Results from Epsilon-Greedy algorithm
    """
    
    # Create figure with more spacing to prevent text overlap
    fig = plt.figure(figsize=(18, 12))
    fig.suptitle('LAB-1: Random Selection vs Epsilon-Greedy Algorithm Comparison\nSHREYAS KUMAR - 23BAI1008', 
                 fontsize=18, fontweight='bold', y=0.98)
    
    # Create 3x2 subplot grid with spacing
    results = [random_results, epsilon_results]
    colors_pair = [['#3498db', '#e74c3c'], ['#2ecc71', '#f39c12']]
    
    # ========================================================================
    # ROW 1: INDIVIDUAL ALGORITHM PERFORMANCE
    # ========================================================================
    
    for idx, result in enumerate(results):
        # Plot 1 & 2: Cumulative Regret
        ax = plt.subplot(3, 2, idx + 1)
        ax.plot(result['regret_list'], linewidth=2.5, color='crimson')
        ax.set_title(f"{result['name']}: Cumulative Regret", 
                    fontweight='bold', fontsize=12, pad=15)
        ax.set_xlabel('Trial Number', fontsize=10)
        ax.set_ylabel('Cumulative Regret', fontsize=10)
        ax.grid(True, alpha=0.3)
        
        # Text box with better positioning
        ax.text(0.98, 0.97, f"Final: {result['regret']:.1f}", 
                transform=ax.transAxes, ha='right', va='top',
                fontsize=10, fontweight='bold',
                bbox=dict(boxstyle='round,pad=0.5', facecolor='wheat', 
                         alpha=0.8, edgecolor='black', linewidth=1))
    
    # ========================================================================
    # ROW 2: AD SELECTION DISTRIBUTION
    # ========================================================================
    
    for idx, result in enumerate(results):
        # Plot 3 & 4: Ad Selection Count
        ax = plt.subplot(3, 2, idx + 3)
        ad_counts = pd.Series(result['chosen_ads']).value_counts()
        bars = ax.bar(ad_counts.index, ad_counts.values, 
                     color=colors_pair[idx], alpha=0.8, 
                     edgecolor='black', linewidth=1.5)
        ax.set_title(f"{result['name']}: Ad Selection Distribution", 
                    fontweight='bold', fontsize=12, pad=15)
        ax.set_xlabel('Ad', fontsize=10)
        ax.set_ylabel('Number of Times Shown', fontsize=10)
        ax.grid(True, alpha=0.3, axis='y')
        
        # Add percentage labels with better spacing
        for i, (ad, count) in enumerate(ad_counts.items()):
            percentage = (count / len(result['chosen_ads'])) * 100
            max_count = ad_counts.values.max()
            # Position text above bar with offset
            ax.text(i, count + (max_count * 0.08), 
                   f'{percentage:.1f}%', 
                   ha='center', va='bottom', fontweight='bold', fontsize=11)
            # Add count inside or below
            ax.text(i, count / 2, f'{count}', 
                   ha='center', va='center', fontweight='bold', 
                   fontsize=10, color='white')
        
        # Add some space at top of y-axis
        ax.set_ylim(0, ad_counts.values.max() * 1.15)
    
    # ========================================================================
    # ROW 3: DIRECT COMPARISON
    # ========================================================================
    
    # Plot 5: Regret Comparison (Line Chart)
    ax = plt.subplot(3, 2, 5)
    ax.plot(random_results['regret_list'], label='Random Selection', 
           linewidth=2.5, color='#3498db', alpha=0.8)
    ax.plot(epsilon_results['regret_list'], label='Epsilon-Greedy', 
           linewidth=2.5, color='#2ecc71', alpha=0.8)
    ax.set_title('Cumulative Regret Comparison', 
                fontweight='bold', fontsize=12, pad=15)
    ax.set_xlabel('Trial Number', fontsize=10)
    ax.set_ylabel('Cumulative Regret', fontsize=10)
    ax.legend(loc='upper left', fontsize=10, framealpha=0.9)
    ax.grid(True, alpha=0.3)
    
    # Plot 6: Performance Metrics Comparison (Bar Chart)
    ax = plt.subplot(3, 2, 6)
    algorithms = ['Random\nSelection', 'Epsilon\nGreedy']
    rewards = [random_results['reward'], epsilon_results['reward']]
    bars = ax.bar(algorithms, rewards, color=['#3498db', '#2ecc71'], 
                 alpha=0.8, edgecolor='black', linewidth=1.5, width=0.6)
    ax.set_title('Total Reward Comparison', 
                fontweight='bold', fontsize=12, pad=15)
    ax.set_ylabel('Total Clicks', fontsize=10)
    ax.grid(True, alpha=0.3, axis='y')
    
    # Add value labels on bars with better positioning
    for bar, reward in zip(bars, rewards):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height + (max(rewards) * 0.02),
               f'{int(reward)}', ha='center', va='bottom', 
               fontweight='bold', fontsize=12)
    
    # Add some space at top
    ax.set_ylim(0, max(rewards) * 1.12)
    
    # Adjust layout to prevent overlap
    plt.tight_layout(rect=[0, 0, 1, 0.96], h_pad=3.0, w_pad=2.5)
    
    # Save with high quality
    plt.savefig('LAB1_MAB_Comparison.png', dpi=300, bbox_inches='tight', 
                facecolor='white', edgecolor='none')
    print(f"\n✓ Visualization saved as 'LAB1_MAB_Comparison.png'")
    plt.show()


def print_comparison_table(random_results, epsilon_results):
    """
    Print a formatted comparison table of the two algorithms
    """
    print("\n" + "="*70)
    print("COMPARISON TABLE")
    print("="*70)
    
    print(f"\n{'Metric':<30} {'Random Selection':<20} {'Epsilon-Greedy':<20}")
    print("-" * 70)
    
    # Total Reward
    print(f"{'Total Reward (Clicks)':<30} {random_results['reward']:<20} "
          f"{epsilon_results['reward']:<20}")
    
    # Final Regret
    print(f"{'Final Cumulative Regret':<30} {random_results['regret']:<20.2f} "
          f"{epsilon_results['regret']:<20.2f}")
    
    # Ad A Selection
    random_a_pct = (random_results['impressions']['A'] / N_TRIALS) * 100
    epsilon_a_pct = (epsilon_results['impressions']['A'] / N_TRIALS) * 100
    print(f"{'Ad A Selection Rate':<30} {random_a_pct:<20.1f}% "
          f"{epsilon_a_pct:<20.1f}%")
    
    # Ad B Selection
    random_b_pct = (random_results['impressions']['B'] / N_TRIALS) * 100
    epsilon_b_pct = (epsilon_results['impressions']['B'] / N_TRIALS) * 100
    print(f"{'Ad B Selection Rate':<30} {random_b_pct:<20.1f}% "
          f"{epsilon_b_pct:<20.1f}%")
    
    print("-" * 70)
    
    # Determine winner
    if epsilon_results['reward'] > random_results['reward']:
        winner = "Epsilon-Greedy"
        improvement = epsilon_results['reward'] - random_results['reward']
        regret_reduction = random_results['regret'] - epsilon_results['regret']
        print(f"\n🏆 WINNER: {winner}")
        print(f"   - {improvement} more clicks than Random Selection")
        print(f"   - {regret_reduction:.2f} less regret than Random Selection")
        print(f"   - {(regret_reduction/random_results['regret']*100):.1f}% regret reduction")
    else:
        print(f"\n🏆 WINNER: Random Selection (unexpected!)")
    
    print("="*70)


# ============================================================================
# MAIN EXECUTION
# ============================================================================

def main():
    """
    Main function to run both algorithms and compare results
    """
    
    # Run Algorithm 1: Random Selection
    random_results = random_selection_algorithm(N_TRIALS)
    
    # Run Algorithm 2: Epsilon-Greedy
    epsilon_results = epsilon_greedy_algorithm(N_TRIALS, epsilon=0.05, n_init=100)
    
    # Compare and visualize results
    visualize_and_compare(random_results, epsilon_results)
    print_comparison_table(random_results, epsilon_results)
    
    # Conclusions
    print("\n" + "="*70)
    print("CONCLUSIONS")
    print("="*70)
    print("""
1. Random Selection:
   - Simplest baseline algorithm
   - No learning - just random 50-50 selection
   - High regret accumulates linearly
   - Both ads shown equally (~50% each)
   - Poor performance for ad selection

2. Epsilon-Greedy:
   - Learns from initial exploration phase
   - Exploits best ad (1-ε)% of time
   - Much lower regret than Random Selection
   - Better ad selected more frequently
   - Good balance of exploration and exploitation

3. Key Insight:
   - Epsilon-Greedy significantly outperforms Random Selection
   - Initial exploration helps identify the better ad
   - Controlled exploitation maximizes rewards
   - The epsilon parameter controls exploration-exploitation trade-off
   
4. Practical Application:
   - In real-world ad selection, Epsilon-Greedy is a simple but effective
     algorithm that balances learning (exploration) with profit maximization
     (exploitation)
   - The choice of epsilon (ε) depends on:
     * Higher ε: More exploration, slower convergence, safer
     * Lower ε: More exploitation, faster convergence, riskier
    """)
    print("="*70 + "\n")


if __name__ == "__main__":
    main()
