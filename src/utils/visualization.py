"""
Visualization utilities for analyzing agent performance
"""

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
from typing import List, Dict, Optional, Tuple
from datetime import datetime, timedelta
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 8)
plt.rcParams['font.size'] = 10

class PerformanceVisualizer:
    """Visualize agent and student performance metrics"""
    
    def __init__(self, save_path: str = "results/"):
        self.save_path = save_path
        
    def plot_learning_curves(self, 
                           episode_rewards: List[float],
                           success_rates: List[float],
                           window_size: int = 50,
                           save_name: str = "learning_curves.png"):
        """Plot learning curves with smoothing"""
        
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10))
        
        # Smooth the data
        episodes = list(range(len(episode_rewards)))
        
        if len(episode_rewards) > window_size:
            smooth_rewards = pd.Series(episode_rewards).rolling(window_size).mean()
            smooth_success = pd.Series(success_rates).rolling(window_size).mean()
        else:
            smooth_rewards = episode_rewards
            smooth_success = success_rates
        
        # Plot rewards
        ax1.plot(episodes, episode_rewards, alpha=0.3, color='blue', label='Raw')
        ax1.plot(episodes, smooth_rewards, color='blue', linewidth=2, 
                label=f'Smoothed (window={window_size})')
        ax1.set_xlabel('Episode')
        ax1.set_ylabel('Total Reward')
        ax1.set_title('Learning Progress: Episode Rewards')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Add trend line
        z = np.polyfit(episodes, episode_rewards, 1)
        p = np.poly1d(z)
        ax1.plot(episodes, p(episodes), "r--", alpha=0.8, linewidth=2, label='Trend')
        
        # Plot success rates
        ax2.plot(episodes, success_rates, alpha=0.3, color='green', label='Raw')
        ax2.plot(episodes, smooth_success, color='green', linewidth=2,
                label=f'Smoothed (window={window_size})')
        ax2.set_xlabel('Episode')
        ax2.set_ylabel('Success Rate')
        ax2.set_title('Learning Progress: Success Rates')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        ax2.set_ylim([0, 1.05])
        
        plt.tight_layout()
        plt.savefig(f"{self.save_path}{save_name}", dpi=300, bbox_inches='tight')
        plt.show()
        
    def plot_thompson_sampling_exploration(self, 
                                         arm_stats: Dict[str, Dict],
                                         save_name: str = "thompson_exploration.png"):
        """Visualize Thompson Sampling arm selection patterns"""
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        # Extract data
        arm_ids = list(arm_stats.keys())[:20]  # Limit to 20 for visibility
        stats = [arm_stats[arm_id] for arm_id in arm_ids]
        
        # 1. Success rates with confidence intervals
        ax = axes[0, 0]
        means = [s['posterior_mean'] for s in stats]
        lower_bounds = [s['credible_interval'][0] for s in stats]
        upper_bounds = [s['credible_interval'][1] for s in stats]
        
        x_pos = np.arange(len(arm_ids))
        ax.bar(x_pos, means, alpha=0.7, color='skyblue')
        ax.errorbar(x_pos, means, 
                   yerr=[np.array(means) - np.array(lower_bounds),
                         np.array(upper_bounds) - np.array(means)],
                   fmt='none', color='black', capsize=5)
        
        ax.set_xlabel('Question ID')
        ax.set_ylabel('Success Rate')
        ax.set_title('Question Success Rates with 95% Credible Intervals')
        ax.set_xticks(x_pos)
        ax.set_xticklabels(arm_ids, rotation=45, ha='right')
        
        # 2. Number of pulls per arm
        ax = axes[0, 1]
        pulls = [s['total_pulls'] for s in stats]
        colors = plt.cm.viridis(np.array(pulls) / max(pulls))
        
        ax.bar(x_pos, pulls, color=colors)
        ax.set_xlabel('Question ID')
        ax.set_ylabel('Number of Selections')
        ax.set_title('Question Selection Frequency')
        ax.set_xticks(x_pos)
        ax.set_xticklabels(arm_ids, rotation=45, ha='right')
        
        # 3. Uncertainty vs Pulls scatter
        ax = axes[1, 0]
        uncertainties = [s['uncertainty'] for s in stats]
        
        scatter = ax.scatter(pulls, uncertainties, s=100, alpha=0.6, c=means,
                           cmap='RdYlGn', vmin=0, vmax=1)
        ax.set_xlabel('Number of Pulls')
        ax.set_ylabel('Uncertainty (CI Width)')
        ax.set_title('Exploration vs Uncertainty')
        
        # Add colorbar
        cbar = plt.colorbar(scatter, ax=ax)
        cbar.set_label('Success Rate')
        
        # 4. Success rate distribution
        ax = axes[1, 1]
        ax.hist(means, bins=20, alpha=0.7, color='green', edgecolor='black')
        ax.axvline(np.mean(means), color='red', linestyle='--', linewidth=2,
                  label=f'Mean: {np.mean(means):.2f}')
        ax.set_xlabel('Success Rate')
        ax.set_ylabel('Count')
        ax.set_title('Distribution of Question Success Rates')
        ax.legend()
        
        plt.tight_layout()
        plt.savefig(f"{self.save_path}{save_name}", dpi=300, bbox_inches='tight')
        plt.show()
        
    def plot_q_learning_policy(self, 
                             q_table: Dict,
                             state_labels: Optional[Dict] = None,
                             save_name: str = "q_learning_policy.png"):
        """Visualize Q-learning policy as heatmap"""
        
        # Convert Q-table to matrix form
        states = list(q_table.keys())[:10]  # Limit for visualization
        if not states:
            print("No states in Q-table to visualize")
            return
            
        # Get all unique actions
        all_actions = set()
        for actions in q_table.values():
            all_actions.update(actions.keys())
        actions = sorted(list(all_actions))
        
        # Create matrix
        q_matrix = np.zeros((len(states), len(actions)))
        for i, state in enumerate(states):
            for j, action in enumerate(actions):
                q_matrix[i, j] = q_table[state].get(action, 0)
        
        # Create heatmap
        plt.figure(figsize=(12, 8))
        sns.heatmap(q_matrix, 
                   xticklabels=[str(a) for a in actions],
                   yticklabels=[str(s) if not state_labels else state_labels.get(s, str(s)) 
                               for s in states],
                   cmap='RdYlGn',
                   center=0,
                   annot=True,
                   fmt='.2f',
                   cbar_kws={'label': 'Q-Value'})
        
        plt.title('Q-Learning Policy Heatmap')
        plt.xlabel('Actions')
        plt.ylabel('States')
        plt.xticks(rotation=45, ha='right')
        plt.tight_layout()
        plt.savefig(f"{self.save_path}{save_name}", dpi=300, bbox_inches='tight')
        plt.show()
        
    def create_interactive_dashboard(self,
                                   session_data: List[Dict],
                                   arm_stats: Dict[str, Dict],
                                   save_name: str = "interactive_dashboard.html"):
        """Create interactive Plotly dashboard"""
        
        # Create subplots
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=('Session Performance Over Time', 
                          'Question Success Rates',
                          'Student Engagement vs Success',
                          'Time Spent Distribution'),
            specs=[[{"type": "scatter"}, {"type": "bar"}],
                  [{"type": "scatter"}, {"type": "histogram"}]]
        )
        
        # 1. Session performance over time
        if session_data:
            sessions = list(range(len(session_data)))
            success_rates = [d.get('success_rate', 0) for d in session_data]
            rewards = [d.get('total_reward', 0) for d in session_data]
            
            fig.add_trace(
                go.Scatter(x=sessions, y=success_rates, name='Success Rate',
                         mode='lines+markers', line=dict(color='green')),
                row=1, col=1
            )
            
            fig.add_trace(
                go.Scatter(x=sessions, y=rewards, name='Total Reward',
                         mode='lines+markers', line=dict(color='blue'),
                         yaxis='y2'),
                row=1, col=1
            )
        
        # 2. Question success rates
        if arm_stats:
            questions = list(arm_stats.keys())[:15]
            success_rates = [arm_stats[q]['posterior_mean'] for q in questions]
            
            fig.add_trace(
                go.Bar(x=questions, y=success_rates, name='Success Rate',
                      marker_color='lightblue'),
                row=1, col=2
            )
        
        # 3. Engagement vs Success (if available in session data)
        if session_data and 'avg_engagement' in session_data[0]:
            engagement = [d.get('avg_engagement', 0.5) for d in session_data]
            success = [d.get('success_rate', 0) for d in session_data]
            
            fig.add_trace(
                go.Scatter(x=engagement, y=success, mode='markers',
                         marker=dict(size=10, color=rewards, colorscale='Viridis'),
                         text=[f"Session {i}" for i in range(len(session_data))],
                         name='Sessions'),
                row=2, col=1
            )
        
        # 4. Time spent distribution (simulated for demo)
        if session_data:
            # Simulate time data if not available
            time_spent = np.random.gamma(2, 30, len(session_data) * 10)
            
            fig.add_trace(
                go.Histogram(x=time_spent, name='Time Spent',
                           marker_color='orange', nbinsx=30),
                row=2, col=2
            )
        
        # Update layout
        fig.update_layout(
            title_text="Adaptive Tutorial Agent Performance Dashboard",
            height=800,
            showlegend=True
        )
        
        # Save interactive plot
        fig.write_html(f"{self.save_path}{save_name}")
        return fig
        
    def plot_student_progress(self,
                            student_profiles: List[Dict],
                            save_name: str = "student_progress.png"):
        """Visualize individual student progress"""
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        # Convert to DataFrame for easier plotting
        df = pd.DataFrame(student_profiles)
        
        # 1. Skill level distribution
        ax = axes[0, 0]
        ax.hist(df['skill_level'], bins=20, alpha=0.7, color='blue', edgecolor='black')
        ax.axvline(df['skill_level'].mean(), color='red', linestyle='--',
                  label=f"Mean: {df['skill_level'].mean():.2f}")
        ax.set_xlabel('Skill Level')
        ax.set_ylabel('Number of Students')
        ax.set_title('Student Skill Level Distribution')
        ax.legend()
        
        # 2. Performance by learning style
        ax = axes[0, 1]
        if 'learning_style' in df.columns:
            style_performance = df.groupby('learning_style')['recent_performance'].mean()
            style_performance.plot(kind='bar', ax=ax, color='green', alpha=0.7)
            ax.set_xlabel('Learning Style')
            ax.set_ylabel('Average Performance')
            ax.set_title('Performance by Learning Style')
            ax.set_xticklabels(ax.get_xticklabels(), rotation=45)
        
        # 3. Engagement vs Frustration
        ax = axes[1, 0]
        if 'engagement_score' in df.columns and 'frustration_level' in df.columns:
            scatter = ax.scatter(df['frustration_level'], df['engagement_score'],
                               c=df['skill_level'], cmap='viridis', s=100, alpha=0.6)
            ax.set_xlabel('Frustration Level')
            ax.set_ylabel('Engagement Score')
            ax.set_title('Student Engagement vs Frustration')
            plt.colorbar(scatter, ax=ax, label='Skill Level')
        
        # 4. Study time vs performance
        ax = axes[1, 1]
        if 'study_time_today' in df.columns:
            ax.scatter(df['study_time_today'], df['recent_performance'],
                      alpha=0.6, s=80, color='purple')
            
            # Add trend line
            z = np.polyfit(df['study_time_today'], df['recent_performance'], 1)
            p = np.poly1d(z)
            ax.plot(df['study_time_today'], p(df['study_time_today']), 
                   "r--", linewidth=2, label='Trend')
            
            ax.set_xlabel('Study Time Today (minutes)')
            ax.set_ylabel('Recent Performance')
            ax.set_title('Study Time vs Performance')
            ax.legend()
        
        plt.tight_layout()
        plt.savefig(f"{self.save_path}{save_name}", dpi=300, bbox_inches='tight')
        plt.show()
        
    def create_summary_report(self,
                            agent_stats: Dict,
                            learning_outcomes: List[Dict],
                            save_name: str = "summary_report.png"):
        """Create a comprehensive summary report"""
        
        fig = plt.figure(figsize=(16, 10))
        gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)
        
        # Title
        fig.suptitle('Adaptive Tutorial Agent - Summary Report', fontsize=16, y=0.98)
        
        # 1. Key metrics (text)
        ax1 = fig.add_subplot(gs[0, :])
        ax1.axis('off')
        
        metrics_text = f"""
        Total Episodes: {agent_stats.get('total_episodes', 0)}
        Total Students: {agent_stats.get('total_students', 0)}
        Average Success Rate: {agent_stats.get('avg_success_rate', 0):.2%}
        Average Engagement: {agent_stats.get('avg_engagement', 0):.2f}
        Model Convergence: {'Yes' if agent_stats.get('converged', False) else 'No'}
        """
        
        ax1.text(0.1, 0.5, metrics_text, fontsize=12, verticalalignment='center',
                bbox=dict(boxstyle="round,pad=0.5", facecolor="lightgray"))
        
        # 2-5. Various plots based on available data
        # Add more visualization components as needed
        
        plt.tight_layout()
        plt.savefig(f"{self.save_path}{save_name}", dpi=300, bbox_inches='tight')
        plt.show()