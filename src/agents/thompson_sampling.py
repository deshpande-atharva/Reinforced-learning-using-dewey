"""
Thompson Sampling for Question Selection
"""

import numpy as np
from typing import List, Dict, Optional, Tuple, Any
import json
from dataclasses import dataclass, asdict
import logging

logger = logging.getLogger(__name__)

@dataclass
class ArmStatistics:
    """Statistics for each arm (question)"""
    arm_id: str
    successes: int
    failures: int
    total_pulls: int
    empirical_mean: float
    last_selected_episode: int
    
    def update(self, reward: bool, episode: int):
        """Update arm statistics with new outcome"""
        self.total_pulls += 1
        if reward:
            self.successes += 1
        else:
            self.failures += 1
        self.empirical_mean = self.successes / self.total_pulls
        self.last_selected_episode = episode

class ThompsonSamplingAgent:
    """
    Contextual Thompson Sampling for question selection
    Uses Beta distribution for modeling success probabilities
    """
    
    def __init__(self, 
                 arm_ids: List[str],
                 prior_alpha: float = 1.0,
                 prior_beta: float = 1.0,
                 context_dim: Optional[int] = None,
                 use_contextual: bool = True):
        
        self.arm_ids = arm_ids
        self.n_arms = len(arm_ids)
        self.prior_alpha = prior_alpha
        self.prior_beta = prior_beta
        
        # Beta distribution parameters for each arm
        self.alpha = np.ones(self.n_arms) * prior_alpha
        self.beta = np.ones(self.n_arms) * prior_beta
        
        # Contextual bandits setup
        self.use_contextual = use_contextual
        self.context_dim = context_dim
        if use_contextual and context_dim:
            # Linear contextual bandits: theta for each arm
            self.theta = np.random.randn(self.n_arms, context_dim) * 0.1
            self.A = [np.eye(context_dim) for _ in range(self.n_arms)]  # Covariance matrices
            self.b = [np.zeros(context_dim) for _ in range(self.n_arms)]  # Reward vectors
        
        # Statistics tracking
        self.arm_stats = {
            arm_id: ArmStatistics(
                arm_id=arm_id,
                successes=0,
                failures=0,
                total_pulls=0,
                empirical_mean=0.0,
                last_selected_episode=0
            ) for arm_id in arm_ids
        }
        
        self.selection_history = []
        self.episode_count = 0
        
    def select_arm(self, context: Optional[np.ndarray] = None, 
                   available_arms: Optional[List[int]] = None) -> Tuple[int, str]:
        """
        Select an arm using Thompson Sampling
        
        Args:
            context: Context vector for contextual bandits
            available_arms: Indices of arms that can be selected
            
        Returns:
            Tuple of (arm_index, arm_id)
        """
        if available_arms is None:
            available_arms = list(range(self.n_arms))
        
        # Sample from posterior for each available arm
        samples = np.zeros(self.n_arms)
        
        for i in available_arms:
            # Base Thompson Sampling
            theta_sample = np.random.beta(self.alpha[i], self.beta[i])
            
            # Contextual adjustment
            if self.use_contextual and context is not None and hasattr(self, 'theta'):
                # Linear contextual bandits
                context_score = np.dot(self.theta[i], context)
                # Combine base probability with context
                theta_sample = self._sigmoid(theta_sample + 0.5 * context_score)
            
            samples[i] = theta_sample
        
        # Mask unavailable arms
        for i in range(self.n_arms):
            if i not in available_arms:
                samples[i] = -np.inf
        
        # Select best arm
        selected_arm = np.argmax(samples)
        
        # Track selection
        self.selection_history.append({
            'episode': self.episode_count,
            'selected_arm': selected_arm,
            'arm_id': self.arm_ids[selected_arm],
            'sample_value': samples[selected_arm],
            'context': context.tolist() if context is not None else None
        })
        
        return selected_arm, self.arm_ids[selected_arm]
    
    def update(self, arm_idx: int, reward: float, context: Optional[np.ndarray] = None):
        """
        Update posterior with observed reward
        
        Args:
            arm_idx: Index of selected arm
            reward: Binary reward (0 or 1)
            context: Context vector if using contextual bandits
        """
        # Update Beta parameters
        if reward > 0.5:  # Success
            self.alpha[arm_idx] += 1
            self.arm_stats[self.arm_ids[arm_idx]].update(True, self.episode_count)
        else:  # Failure
            self.beta[arm_idx] += 1
            self.arm_stats[self.arm_ids[arm_idx]].update(False, self.episode_count)
        
        # Update contextual parameters
        if self.use_contextual and context is not None and hasattr(self, 'A'):
            # Update linear contextual bandit parameters
            self.A[arm_idx] += np.outer(context, context)
            self.b[arm_idx] += reward * context
            
            # Update theta estimate
            try:
                A_inv = np.linalg.inv(self.A[arm_idx])
                self.theta[arm_idx] = np.dot(A_inv, self.b[arm_idx])
            except np.linalg.LinAlgError:
                # Handle singular matrix
                self.theta[arm_idx] += 0.01 * (reward - 0.5) * context
    
    def _sigmoid(self, x: float) -> float:
        """Sigmoid function to bound values between 0 and 1"""
        return 1 / (1 + np.exp(-np.clip(x, -10, 10)))
    
    def get_arm_statistics(self) -> Dict[str, Dict[str, float]]:
        """Get detailed statistics for each arm"""
        stats = {}
        
        for i, arm_id in enumerate(self.arm_ids):
            arm_stat = self.arm_stats[arm_id]
            
            # Posterior mean
            posterior_mean = self.alpha[i] / (self.alpha[i] + self.beta[i])
            
            # Credible interval (95%)
            lower = np.percentile(np.random.beta(self.alpha[i], self.beta[i], 10000), 2.5)
            upper = np.percentile(np.random.beta(self.alpha[i], self.beta[i], 10000), 97.5)
            
            stats[arm_id] = {
                'posterior_mean': posterior_mean,
                'empirical_mean': arm_stat.empirical_mean,
                'total_pulls': arm_stat.total_pulls,
                'successes': arm_stat.successes,
                'failures': arm_stat.failures,
                'credible_interval': (lower, upper),
                'uncertainty': upper - lower,
                'last_selected': arm_stat.last_selected_episode
            }
        
        return stats
    
    def increment_episode(self):
        """Increment episode counter"""
        self.episode_count += 1
    
    def get_exploration_stats(self) -> Dict[str, Any]:
        """Get exploration statistics"""
        pulls_per_arm = [self.arm_stats[arm_id].total_pulls for arm_id in self.arm_ids]
        
        return {
            'total_selections': sum(pulls_per_arm),
            'episodes': self.episode_count,
            'pulls_per_arm': {
                arm_id: pulls for arm_id, pulls in zip(self.arm_ids, pulls_per_arm)
            },
            'least_explored_arm': self.arm_ids[np.argmin(pulls_per_arm)],
            'most_explored_arm': self.arm_ids[np.argmax(pulls_per_arm)],
            'exploration_variance': np.var(pulls_per_arm)
        }
    
    def save(self, filepath: str):
        """Save agent state"""
        data = {
            'arm_ids': self.arm_ids,
            'alpha': self.alpha.tolist(),
            'beta': self.beta.tolist(),
            'prior_alpha': self.prior_alpha,
            'prior_beta': self.prior_beta,
            'use_contextual': self.use_contextual,
            'context_dim': self.context_dim,
            'episode_count': self.episode_count,
            'arm_statistics': {
                arm_id: asdict(stats) for arm_id, stats in self.arm_stats.items()
            }
        }
        
        if hasattr(self, 'theta'):
            data['theta'] = self.theta.tolist()
        
        with open(filepath, 'w') as f:
            json.dump(data, f, indent=2)
        
        logger.info(f"Thompson Sampling agent saved to {filepath}")
    
    def load(self, filepath: str):
        """Load agent state"""
        with open(filepath, 'r') as f:
            data = json.load(f)
        
        self.arm_ids = data['arm_ids']
        self.n_arms = len(self.arm_ids)
        self.alpha = np.array(data['alpha'])
        self.beta = np.array(data['beta'])
        self.prior_alpha = data['prior_alpha']
        self.prior_beta = data['prior_beta']
        self.use_contextual = data['use_contextual']
        self.context_dim = data.get('context_dim')
        self.episode_count = data['episode_count']
        
        # Restore arm statistics
        self.arm_stats = {}
        for arm_id, stats_dict in data['arm_statistics'].items():
            self.arm_stats[arm_id] = ArmStatistics(**stats_dict)
        
        # Restore contextual parameters
        if 'theta' in data:
            self.theta = np.array(data['theta'])
            # Reinitialize A and b matrices
            self.A = [np.eye(self.context_dim) for _ in range(self.n_arms)]
            self.b = [np.zeros(self.context_dim) for _ in range(self.n_arms)]
        
        logger.info(f"Thompson Sampling agent loaded from {filepath}")
    
    def reset(self):
        """Reset agent to initial state"""
        self.alpha = np.ones(self.n_arms) * self.prior_alpha
        self.beta = np.ones(self.n_arms) * self.prior_beta
        
        for arm_stat in self.arm_stats.values():
            arm_stat.successes = 0
            arm_stat.failures = 0
            arm_stat.total_pulls = 0
            arm_stat.empirical_mean = 0.0
            arm_stat.last_selected_episode = 0
        
        self.selection_history.clear()
        self.episode_count = 0
        
        if hasattr(self, 'theta'):
            self.theta = np.random.randn(self.n_arms, self.context_dim) * 0.1
            self.A = [np.eye(self.context_dim) for _ in range(self.n_arms)]
            self.b = [np.zeros(self.context_dim) for _ in range(self.n_arms)]