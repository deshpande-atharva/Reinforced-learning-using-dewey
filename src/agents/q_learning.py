"""
Q-Learning Agent for Presentation Strategy Selection
"""

import numpy as np
from collections import defaultdict
from typing import Dict, Tuple, Any
import json
import logging

logger = logging.getLogger(__name__)

class QLearningAgent:
    """Q-Learning agent for selecting presentation strategies"""
    
    def __init__(self, 
                 state_space_size: int,
                 action_space: list,
                 learning_rate: float = 0.1,
                 discount_factor: float = 0.95,
                 epsilon: float = 0.1,
                 epsilon_decay: float = 0.995,
                 epsilon_min: float = 0.01):
        
        self.state_space_size = state_space_size
        self.action_space = action_space
        self.action_space_size = len(action_space)
        
        # Hyperparameters
        self.lr = learning_rate
        self.gamma = discount_factor
        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.epsilon_min = epsilon_min
        
        # Q-table: state -> action -> value
        self.q_table = defaultdict(lambda: defaultdict(float))
        
        # Tracking
        self.training_history = []
        self.episode_count = 0
        
    def get_state_key(self, state: Dict[str, Any]) -> Tuple:
        """Convert state dict to hashable key"""
        return tuple(sorted(state.items()))
    
    def select_action(self, state: Dict[str, Any], training: bool = True) -> Tuple[str, str]:
        """Epsilon-greedy action selection"""
        state_key = self.get_state_key(state)
        
        # Exploration
        if training and np.random.random() < self.epsilon:
            return self.action_space[np.random.randint(self.action_space_size)]
        
        # Exploitation
        q_values = self.q_table[state_key]
        if not q_values:
            return self.action_space[np.random.randint(self.action_space_size)]
        
        # Get all actions with max Q-value
        max_q = max(q_values.values())
        best_actions = [action for action, q in q_values.items() if q == max_q]
        
        return best_actions[np.random.randint(len(best_actions))]
    
    def update(self, state: Dict[str, Any], action: Tuple[str, str], 
               reward: float, next_state: Dict[str, Any], done: bool = False):
        """Q-learning update rule"""
        state_key = self.get_state_key(state)
        next_state_key = self.get_state_key(next_state)
        
        # Current Q-value
        current_q = self.q_table[state_key][action]
        
        # Next state value
        if done:
            next_state_value = 0
        else:
            next_q_values = self.q_table[next_state_key]
            next_state_value = max(next_q_values.values()) if next_q_values else 0
        
        # Q-learning formula
        td_target = reward + self.gamma * next_state_value
        td_error = td_target - current_q
        new_q = current_q + self.lr * td_error
        
        self.q_table[state_key][action] = new_q
        
        # Track for analysis
        self.training_history.append({
            'state': state,
            'action': action,
            'reward': reward,
            'td_error': td_error,
            'q_value': new_q
        })
        
    def decay_epsilon(self):
        """Decay exploration rate"""
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
        self.episode_count += 1
        
    def get_policy(self) -> Dict[str, Tuple[str, str]]:
        """Extract learned policy"""
        policy = {}
        for state_key, actions in self.q_table.items():
            if actions:
                best_action = max(actions.items(), key=lambda x: x[1])[0]
                policy[str(state_key)] = best_action
        return policy
    
    def get_q_values(self, state: Dict[str, Any]) -> Dict[Tuple[str, str], float]:
        """Get Q-values for a state"""
        state_key = self.get_state_key(state)
        return dict(self.q_table[state_key])
    
    def save(self, filepath: str):
        """Save Q-table and parameters"""
        # Convert Q-table to JSON-serializable format
        q_table_serializable = {}
        for state_key, actions in self.q_table.items():
            # Convert state tuple to string
            state_str = str(state_key)
            q_table_serializable[state_str] = {}
            
            for action_key, value in actions.items():
                # Convert action tuple to string
                action_str = str(action_key)
                q_table_serializable[state_str][action_str] = value
        
        data = {
            'q_table': q_table_serializable,
            'hyperparameters': {
                'learning_rate': self.lr,
                'discount_factor': self.gamma,
                'epsilon': self.epsilon,
                'epsilon_decay': self.epsilon_decay,
                'epsilon_min': self.epsilon_min
            },
            'episode_count': self.episode_count,
            'action_space': [str(action) for action in self.action_space]  # Convert tuples to strings
        }
        
        with open(filepath, 'w') as f:
            json.dump(data, f, indent=2)
        
        logger.info(f"Q-Learning agent saved to {filepath}")
    
    def load(self, filepath: str):
        """Load Q-table and parameters"""
        with open(filepath, 'r') as f:
            data = json.load(f)
        
        # Restore Q-table
        self.q_table.clear()
        for state_str, actions in data['q_table'].items():
            state_key = eval(state_str)  # Convert string back to tuple
            for action_str, value in actions.items():
                action = eval(action_str) if action_str.startswith('(') else action_str
                self.q_table[state_key][action] = value
        
        # Restore hyperparameters
        params = data['hyperparameters']
        self.lr = params['learning_rate']
        self.gamma = params['discount_factor']
        self.epsilon = params['epsilon']
        self.epsilon_decay = params['epsilon_decay']
        self.epsilon_min = params['epsilon_min']
        
        self.episode_count = data.get('episode_count', 0)
        self.action_space = data.get('action_space', self.action_space)
        
        logger.info(f"Q-Learning agent loaded from {filepath}")
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get agent statistics"""
        total_states = len(self.q_table)
        total_state_actions = sum(len(actions) for actions in self.q_table.values())
        
        q_values = []
        for actions in self.q_table.values():
            q_values.extend(actions.values())
        
        stats = {
            'total_states_visited': total_states,
            'total_state_action_pairs': total_state_actions,
            'episodes_trained': self.episode_count,
            'current_epsilon': self.epsilon,
            'q_value_stats': {
                'mean': np.mean(q_values) if q_values else 0,
                'std': np.std(q_values) if q_values else 0,
                'min': min(q_values) if q_values else 0,
                'max': max(q_values) if q_values else 0
            }
        }
        
        return stats