"""
Main execution script for Dewey Framework Adaptive Tutorial Agent
"""

import sys
import os

# Fix imports by adding current directory to path
if __name__ == "__main__":
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import logging
import argparse
from datetime import datetime
import numpy as np
import json
from typing import List, Dict, Tuple

# Import our modules - use relative imports since we're in src/
from agents.q_learning import QLearningAgent
from agents.thompson_sampling import ThompsonSamplingAgent
from models.student_model import (
    StudentProfile, Question, LearningOutcome, QuestionBank,
    DifficultyLevel, LearningStyle
)
from utils.visualization import PerformanceVisualizer
from tools.dewey_integration import DeweyConnector
from tools.analytics import AnalyticsEngine

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

class DeweyAdaptiveTutorialSystem:
    """Main system combining Q-Learning and Thompson Sampling"""
    
    def __init__(self, question_bank: QuestionBank, config: Dict):
        self.question_bank = question_bank
        self.config = config
        
        # Initialize RL agents
        self.q_agent = QLearningAgent(
            state_space_size=config['state_space_size'],
            action_space=self._get_action_space(),
            learning_rate=config['q_learning_rate'],
            discount_factor=config['discount_factor'],
            epsilon=config['initial_epsilon']
        )
        
        # Thompson Sampling for question selection
        question_ids = [q.question_id for q in question_bank.get_all_questions()]
        self.thompson_agent = ThompsonSamplingAgent(
            arm_ids=question_ids,
            prior_alpha=config['thompson_prior_alpha'],
            prior_beta=config['thompson_prior_beta'],
            context_dim=9,  # Student context vector size
            use_contextual=True
        )
        
        # Analytics and visualization
        self.analytics = AnalyticsEngine()
        self.visualizer = PerformanceVisualizer(save_path=config['results_path'])
        
        # Session tracking
        self.sessions = []
        self.current_session = None
        
    def _get_action_space(self) -> List[Tuple[str, str]]:
        """Define action space for Q-learning"""
        presentation_strategies = ['standard', 'scaffolded', 'gamified', 'collaborative']
        hint_strategies = ['no_hints', 'on_demand', 'progressive', 'full_support']
        return [(p, h) for p in presentation_strategies for h in hint_strategies]
    
    def start_session(self, student: StudentProfile) -> Dict:
        """Start a new learning session"""
        self.current_session = {
            'session_id': f"session_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
            'student_id': student.student_id,
            'start_time': datetime.now(),
            'questions': [],
            'outcomes': [],
            'total_reward': 0.0
        }
        logger.info(f"Started session {self.current_session['session_id']} for student {student.student_id}")
        return self.current_session
    
    def select_next_question(self, student: StudentProfile) -> Question:
        """Use Thompson Sampling to select next question"""
        # Get student context
        context = student.to_context_vector()
        
        # Get available questions (not recently attempted)
        recent_questions = [q['question'].question_id for q in self.current_session['questions'][-5:]]
        all_indices = list(range(len(self.question_bank.get_all_questions())))
        available_indices = [i for i in all_indices 
                           if self.question_bank.get_all_questions()[i].question_id not in recent_questions]
        
        # Select using Thompson Sampling
        arm_idx, question_id = self.thompson_agent.select_arm(context, available_indices)
        question = self.question_bank.questions[question_id]
        
        logger.info(f"Selected question {question_id} (difficulty: {question.difficulty.value}) for student {student.student_id}")
        return question
    
    def select_presentation_strategy(self, student: StudentProfile, question: Question) -> Tuple[str, str]:
        """Use Q-Learning to select presentation strategy"""
        # Create state representation
        state = student.to_state_dict()
        state['question_difficulty'] = question.difficulty_value
        state['question_type'] = hash(question.question_type) % 10 / 10.0  # Normalize
        
        # Select action using Q-learning
        action = self.q_agent.select_action(state, training=True)
        
        logger.info(f"Selected strategy: {action}")
        return action
    
    def process_learning_outcome(self, student: StudentProfile, question: Question,
                               strategy: Tuple[str, str], outcome: LearningOutcome) -> StudentProfile:
        """Process outcome and update models"""
        # Calculate reward
        reward = outcome.calculate_reward()
        
        # Update student state
        updated_student = self._update_student_state(student, question, outcome)
        
        # Update Q-learning
        new_state = updated_student.to_state_dict()
        new_state['question_difficulty'] = question.difficulty_value
        new_state['question_type'] = hash(question.question_type) % 10 / 10.0
        
        old_state = student.to_state_dict()
        old_state['question_difficulty'] = question.difficulty_value
        old_state['question_type'] = hash(question.question_type) % 10 / 10.0
        
        self.q_agent.update(old_state, strategy, reward, new_state)
        
        # Update Thompson Sampling
        arm_idx = self.question_bank.get_all_questions().index(question)
        bandit_reward = 1.0 if outcome.correct else 0.0
        self.thompson_agent.update(arm_idx, bandit_reward, student.to_context_vector())
        
        # Update session
        self.current_session['questions'].append({
            'question': question,
            'strategy': strategy,
            'timestamp': datetime.now()
        })
        self.current_session['outcomes'].append(outcome)
        self.current_session['total_reward'] += reward
        
        # Update question statistics
        question.update_statistics(outcome.correct, outcome.time_spent)
        
        logger.info(f"Processed outcome: correct={outcome.correct}, reward={reward:.2f}")
        return updated_student
    
    def _update_student_state(self, student: StudentProfile, 
                            question: Question, outcome: LearningOutcome) -> StudentProfile:
        """Update student profile based on outcome"""
        # Update performance
        student.update_performance(outcome.correct, question.difficulty_value)
        
        # Update topic-specific skills
        if question.topic not in student.skill_by_topic:
            student.skill_by_topic[question.topic] = student.skill_level
        
        if outcome.correct:
            topic_gain = 0.05 * (1 + question.difficulty_value)
            student.skill_by_topic[question.topic] = min(1.0, 
                student.skill_by_topic[question.topic] + topic_gain)
            
            # Add to mastered topics if high enough
            if (student.skill_by_topic[question.topic] > 0.8 and 
                question.topic not in student.topics_mastered):
                student.topics_mastered.append(question.topic)
        
        # Update psychological metrics
        if outcome.correct and outcome.attempts_used == 1:
            student.confidence_level = min(1.0, student.confidence_level + 0.05)
            student.frustration_level = max(0.0, student.frustration_level - 0.1)
        elif not outcome.correct:
            student.confidence_level = max(0.0, student.confidence_level - 0.03)
            if question.difficulty_value > student.skill_level + 0.3:
                student.frustration_level = min(1.0, student.frustration_level + 0.15)
        
        # Update engagement
        student.engagement_score = 0.8 * student.engagement_score + 0.2 * outcome.engagement_level
        
        # Update time tracking
        student.study_time_today += outcome.time_spent / 60.0
        student.total_study_time += outcome.time_spent / 60.0
        student.last_active = datetime.now()
        
        return student
    
    def end_session(self) -> Dict:
        """End current session and return summary"""
        if not self.current_session:
            return {}
        
        self.current_session['end_time'] = datetime.now()
        duration = (self.current_session['end_time'] - self.current_session['start_time']).total_seconds() / 60.0
        
        # Calculate session metrics
        correct_count = sum(1 for o in self.current_session['outcomes'] if o.correct)
        total_questions = len(self.current_session['outcomes'])
        
        summary = {
            'session_id': self.current_session['session_id'],
            'duration_minutes': duration,
            'questions_attempted': total_questions,
            'correct_answers': correct_count,
            'success_rate': correct_count / total_questions if total_questions > 0 else 0,
            'total_reward': self.current_session['total_reward'],
            'avg_confidence': np.mean([o.confidence_after for o in self.current_session['outcomes']]),
            'avg_engagement': np.mean([o.engagement_level for o in self.current_session['outcomes']])
        }
        
        # Store session
        self.sessions.append(self.current_session)
        self.current_session = None
        
        # Update episode counts
        self.q_agent.decay_epsilon()
        self.thompson_agent.increment_episode()
        
        logger.info(f"Session ended: {summary}")
        return summary
    
    def train(self, num_episodes: int, students_per_episode: int = 5):
        """Main training loop"""
        logger.info(f"Starting training: {num_episodes} episodes, {students_per_episode} students per episode")
        
        episode_rewards = []
        episode_success_rates = []
        
        for episode in range(num_episodes):
            episode_reward = 0
            episode_successes = 0
            episode_questions = 0
            
            # Train with multiple students per episode
            for _ in range(students_per_episode):
                # Create random student
                student = self._create_random_student()
                
                # Start session
                self.start_session(student)
                
                # Run learning session
                session_length = np.random.randint(8, 15)
                for _ in range(session_length):
                    # Select question
                    question = self.select_next_question(student)
                    
                    # Select strategy
                    strategy = self.select_presentation_strategy(student, question)
                    
                    # Simulate outcome
                    outcome = self._simulate_outcome(student, question, strategy)
                    
                    # Process outcome
                    student = self.process_learning_outcome(student, question, strategy, outcome)
                    
                    # Track metrics
                    episode_reward += outcome.calculate_reward()
                    episode_successes += 1 if outcome.correct else 0
                    episode_questions += 1
                
                # End session
                self.end_session()
            
            # Track episode metrics
            episode_rewards.append(episode_reward)
            episode_success_rates.append(episode_successes / episode_questions if episode_questions > 0 else 0)
            
            # Log progress
            if episode % 10 == 0:
                avg_reward = np.mean(episode_rewards[-10:])
                avg_success = np.mean(episode_success_rates[-10:])
                logger.info(f"Episode {episode}: Avg Reward={avg_reward:.2f}, Success Rate={avg_success:.2%}")
                
                # Save checkpoints
                if episode % 50 == 0:
                    self.save_checkpoint(f"checkpoint_episode_{episode}")
        
        # Final visualization
        self.visualizer.plot_learning_curves(episode_rewards, episode_success_rates)
        
        # Generate final report
        self._generate_training_report(episode_rewards, episode_success_rates)
        
        return episode_rewards, episode_success_rates
    
    def _create_random_student(self) -> StudentProfile:
        """Create a random student for training"""
        student_id = f"STU_{np.random.randint(10000, 99999)}"
        
        return StudentProfile(
            student_id=student_id,
            name=f"Student {student_id}",
            grade_level=np.random.randint(9, 13),
            skill_level=np.random.uniform(0.2, 0.8),
            recent_performance=0.5,
            frustration_level=np.random.uniform(0.1, 0.4),
            engagement_score=np.random.uniform(0.5, 0.9),
            confidence_level=np.random.uniform(0.4, 0.8),
            motivation_score=np.random.uniform(0.5, 0.9),
            learning_style=np.random.choice(list(LearningStyle)),
            preferred_difficulty_offset=np.random.uniform(-0.1, 0.1),
            preferred_session_length=np.random.randint(8, 15)
        )
    
    def _simulate_outcome(self, student: StudentProfile, question: Question,
                         strategy: Tuple[str, str]) -> LearningOutcome:
        """Simulate student interaction with question"""
        presentation, hints = strategy
        
        # Calculate success probability
        skill_diff = student.skill_level - question.difficulty_value
        base_prob = 1 / (1 + np.exp(-5 * skill_diff))
        
        # Modify based on strategy
        if presentation == 'scaffolded':
            base_prob += 0.1
        elif presentation == 'gamified' and student.learning_style == LearningStyle.VISUAL:
            base_prob += 0.15
        elif presentation == 'collaborative':
            base_prob += 0.05
        
        if hints == 'full_support':
            base_prob = min(base_prob + 0.2, 0.95)
        elif hints == 'progressive':
            base_prob = min(base_prob + 0.1, 0.9)
        
        # Account for student state
        base_prob *= (1 - 0.3 * student.frustration_level)
        base_prob *= (0.8 + 0.2 * student.engagement_score)
        
        # Simulate attempts
        attempts = 1
        correct = False
        hints_used = []
        
        for attempt in range(min(3, question.max_attempts)):
            if np.random.random() < base_prob:
                correct = True
                break
            attempts += 1
            base_prob += 0.1  # Learning from mistakes
            
            # Hint usage
            if hints != 'no_hints' and np.random.random() < (0.7 - student.skill_level):
                hints_used.append(attempt)
        
        # Calculate other metrics
        time_spent = question.estimated_time * (0.8 + np.random.random() * 0.4) * np.sqrt(attempts)
        confidence_before = student.confidence_level
        confidence_after = min(1.0, confidence_before + (0.1 if correct else -0.05))
        
        # Engagement based on strategy and outcome
        engagement = 0.5
        if presentation == 'gamified':
            engagement += 0.2
        if correct and attempts == 1:
            engagement += 0.1
        engagement = min(1.0, engagement + np.random.normal(0, 0.1))
        
        # Create outcome
        return LearningOutcome(
            question=question,
            student_id=student.student_id,
            timestamp=datetime.now(),
            correct=correct,
            attempts_used=attempts,
            time_spent=time_spent,
            hints_used=hints_used,
            hint_effectiveness=0.3 * len(hints_used),
            confidence_before=confidence_before,
            confidence_after=confidence_after,
            frustration_level=student.frustration_level,
            engagement_level=engagement,
            knowledge_gain=0.1 if correct else 0.0
        )
    
    def evaluate(self, test_students: List[StudentProfile]) -> Dict:
        """Evaluate trained model on test students"""
        logger.info(f"Evaluating on {len(test_students)} test students")
        
        results = {
            'overall_success_rate': 0,
            'avg_reward': 0,
            'avg_engagement': 0,
            'avg_confidence_gain': 0,
            'by_skill_level': {},
            'by_learning_style': {}
        }
        
        all_outcomes = []
        all_rewards = []
        
        for student in test_students:
            self.start_session(student)
            session_outcomes = []
            session_rewards = []
            
            # Fixed evaluation length
            for _ in range(10):
                question = self.select_next_question(student)
                strategy = self.select_presentation_strategy(student, question)
                outcome = self._simulate_outcome(student, question, strategy)
                student = self.process_learning_outcome(student, question, strategy, outcome)
                
                session_outcomes.append(outcome)
                session_rewards.append(outcome.calculate_reward())
            
            self.end_session()
            
            all_outcomes.extend(session_outcomes)
            all_rewards.extend(session_rewards)
            
            # Track by skill level
            skill_bucket = 'beginner' if student.skill_level < 0.4 else 'intermediate' if student.skill_level < 0.7 else 'advanced'
            if skill_bucket not in results['by_skill_level']:
                results['by_skill_level'][skill_bucket] = []
            results['by_skill_level'][skill_bucket].extend(session_outcomes)
            
            # Track by learning style
            style = student.learning_style.value
            if style not in results['by_learning_style']:
                results['by_learning_style'][style] = []
            results['by_learning_style'][style].extend(session_outcomes)
        
        # Calculate overall metrics
        results['overall_success_rate'] = sum(1 for o in all_outcomes if o.correct) / len(all_outcomes)
        results['avg_reward'] = np.mean(all_rewards)
        results['avg_engagement'] = np.mean([o.engagement_level for o in all_outcomes])
        results['avg_confidence_gain'] = np.mean([o.confidence_after - o.confidence_before for o in all_outcomes])
        
        # Calculate metrics by subgroup
        for group, outcomes in results['by_skill_level'].items():
            success_rate = sum(1 for o in outcomes if o.correct) / len(outcomes)
            results['by_skill_level'][group] = {
                'success_rate': success_rate,
                'count': len(outcomes)
            }
        
        for style, outcomes in results['by_learning_style'].items():
            success_rate = sum(1 for o in outcomes if o.correct) / len(outcomes)
            results['by_learning_style'][style] = {
                'success_rate': success_rate,
                'count': len(outcomes)
            }
        
        return results
    
    def save_checkpoint(self, name: str):
        """Save model checkpoint"""
        checkpoint_dir = os.path.join(self.config['results_path'], 'checkpoints', name)
        os.makedirs(checkpoint_dir, exist_ok=True)
        
        # Save Q-learning agent
        self.q_agent.save(os.path.join(checkpoint_dir, 'q_agent.json'))
        
        # Save Thompson Sampling agent
        self.thompson_agent.save(os.path.join(checkpoint_dir, 'thompson_agent.json'))
        
        # Save metadata
        metadata = {
            'timestamp': datetime.now().isoformat(),
            'total_sessions': len(self.sessions),
            'config': self.config
        }
        
        with open(os.path.join(checkpoint_dir, 'metadata.json'), 'w') as f:
            json.dump(metadata, f, indent=2)
        
        logger.info(f"Checkpoint saved: {name}")
    
    def load_checkpoint(self, name: str):
        """Load model checkpoint"""
        checkpoint_dir = os.path.join(self.config['results_path'], 'checkpoints', name)
        
        # Load agents
        self.q_agent.load(os.path.join(checkpoint_dir, 'q_agent.json'))
        self.thompson_agent.load(os.path.join(checkpoint_dir, 'thompson_agent.json'))
        
        logger.info(f"Checkpoint loaded: {name}")
    
    def _generate_training_report(self, episode_rewards: List[float], 
                                success_rates: List[float]):
        """Generate comprehensive training report"""
        report = {
            'training_summary': {
                'total_episodes': len(episode_rewards),
                'final_avg_reward': np.mean(episode_rewards[-10:]),
                'final_success_rate': np.mean(success_rates[-10:]),
                'improvement': {
                    'reward': (np.mean(episode_rewards[-10:]) - np.mean(episode_rewards[:10])) / np.mean(episode_rewards[:10]),
                    'success_rate': (np.mean(success_rates[-10:]) - np.mean(success_rates[:10])) / np.mean(success_rates[:10])
                }
            },
            'q_learning_stats': self.q_agent.get_statistics(),
            'thompson_sampling_stats': self.thompson_agent.get_exploration_stats(),
            'question_performance': self.thompson_agent.get_arm_statistics()
        }
        
        # Save report
        report_path = os.path.join(self.config['results_path'], 'training_report.json')
        with open(report_path, 'w') as f:
            json.dump(report, f, indent=2)
        
        logger.info(f"Training report saved to {report_path}")
        
        # Create visualizations
        self.visualizer.plot_thompson_sampling_exploration(
            self.thompson_agent.get_arm_statistics()
        )
        
        # Create interactive dashboard
        session_data = [
            {
                'success_rate': sum(1 for o in s['outcomes'] if o.correct) / len(s['outcomes']) if s['outcomes'] else 0,
                'total_reward': s['total_reward'],
                'avg_engagement': np.mean([o.engagement_level for o in s['outcomes']]) if s['outcomes'] else 0
            }
            for s in self.sessions[-100:]  # Last 100 sessions
        ]
        
        self.visualizer.create_interactive_dashboard(
            session_data,
            self.thompson_agent.get_arm_statistics()
        )


def create_sample_question_bank() -> QuestionBank:
    """Create sample questions for testing"""
    bank = QuestionBank()
    
    topics = ['algebra', 'geometry', 'calculus', 'statistics', 'trigonometry']
    difficulties = list(DifficultyLevel)
    
    for i in range(100):
        topic = np.random.choice(topics)
        difficulty = np.random.choice(difficulties)
        
        # Create prerequisites
        prereqs = []
        if difficulty.numeric_value > 0.5:
            prereqs = list(np.random.choice(topics, size=np.random.randint(0, 3), replace=False))
        
        question = Question(
            question_id=f"Q{i:04d}",
            content=f"Sample question {i} about {topic}",
            topic=topic,
            subtopic=f"{topic}_subtopic_{i % 5}",
            difficulty=difficulty,
            question_type=np.random.choice(['multiple_choice', 'open_ended', 'interactive']),
            estimated_time=30 + np.random.randint(0, 90),
            max_attempts=3,
            prerequisites=prereqs,
            learning_objectives=[f"Understand {topic} concept {i % 10}"],
            skills_tested=[topic, 'problem_solving'],
            hints=[f"Hint {j+1}" for j in range(np.random.randint(1, 4))],
            detailed_solution=f"Solution for question {i}"
        )
        
        bank.add_question(question)
    
    return bank


def main():
    """Main execution function"""
    parser = argparse.ArgumentParser(description='Dewey Adaptive Tutorial System')
    parser.add_argument('--mode', choices=['train', 'evaluate', 'demo'], default='train',
                       help='Execution mode')
    parser.add_argument('--episodes', type=int, default=100,
                       help='Number of training episodes')
    parser.add_argument('--students-per-episode', type=int, default=5,
                       help='Students per training episode')
    parser.add_argument('--checkpoint', type=str, default=None,
                       help='Load from checkpoint')
    parser.add_argument('--config', type=str, default='config.json',
                       help='Configuration file')
    
    args = parser.parse_args()
    
    # Load configuration
    if os.path.exists(args.config):
        with open(args.config, 'r') as f:
            config = json.load(f)
    else:
        # Default configuration
        config = {
            'state_space_size': 1000,
            'q_learning_rate': 0.1,
            'discount_factor': 0.95,
            'initial_epsilon': 0.2,
            'thompson_prior_alpha': 1.0,
            'thompson_prior_beta': 1.0,
            'results_path': 'results/'
        }
    
    # Create directories
    os.makedirs(config['results_path'], exist_ok=True)
    os.makedirs(os.path.join(config['results_path'], 'checkpoints'), exist_ok=True)
    
    # Create question bank
    logger.info("Creating question bank...")
    question_bank = create_sample_question_bank()
    
    # Initialize system
    system = DeweyAdaptiveTutorialSystem(question_bank, config)
    
    # Load checkpoint if specified
    if args.checkpoint:
        system.load_checkpoint(args.checkpoint)
    
    if args.mode == 'train':
        # Train the system
        logger.info("Starting training...")
        episode_rewards, success_rates = system.train(
            num_episodes=args.episodes,
            students_per_episode=args.students_per_episode
        )
        
        # Save final model
        system.save_checkpoint('final_model')
        
        # Evaluate on test set
        logger.info("Evaluating on test students...")
        test_students = [system._create_random_student() for _ in range(50)]
        results = system.evaluate(test_students)
        
        print("\n=== Evaluation Results ===")
        print(f"Overall Success Rate: {results['overall_success_rate']:.2%}")
        print(f"Average Reward: {results['avg_reward']:.2f}")
        print(f"Average Engagement: {results['avg_engagement']:.2f}")
        print(f"Average Confidence Gain: {results['avg_confidence_gain']:.3f}")
        
        print("\nBy Skill Level:")
        for level, metrics in results['by_skill_level'].items():
            print(f"  {level}: {metrics['success_rate']:.2%} (n={metrics['count']})")
        
        print("\nBy Learning Style:")
        for style, metrics in results['by_learning_style'].items():
            print(f"  {style}: {metrics['success_rate']:.2%} (n={metrics['count']})")
    
    elif args.mode == 'evaluate':
        # Evaluate existing model
        if not args.checkpoint:
            logger.error("Checkpoint required for evaluation mode")
            return
        
        test_students = [system._create_random_student() for _ in range(100)]
        results = system.evaluate(test_students)
        
        # Save evaluation results
        with open(os.path.join(config['results_path'], 'evaluation_results.json'), 'w') as f:
            json.dump(results, f, indent=2)
        
        print("Evaluation complete. Results saved.")
    
    elif args.mode == 'demo':
        # Interactive demo
        print("\n=== Dewey Adaptive Tutorial System Demo ===")
        
        # Create a demo student
        student = StudentProfile(
            student_id="DEMO001",
            name="Demo Student",
            grade_level=10,
            skill_level=0.5,
            recent_performance=0.5,
            learning_style=LearningStyle.VISUAL
        )
        
        print(f"\nStudent Profile: {student.name}")
        print(f"Skill Level: {student.skill_level:.2f}")
        print(f"Learning Style: {student.learning_style.value}")
        
        # Start demo session
        system.start_session(student)
        
        for i in range(5):
            print(f"\n--- Question {i+1} ---")
            
            # Select question
            question = system.select_next_question(student)
            print(f"Topic: {question.topic}")
            print(f"Difficulty: {question.difficulty.value}")
            print(f"Question: {question.content}")
            
            # Select strategy
            strategy = system.select_presentation_strategy(student, question)
            print(f"Strategy: {strategy}")
            
            # Simulate outcome
            outcome = system._simulate_outcome(student, question, strategy)
            print(f"Result: {'Correct' if outcome.correct else 'Incorrect'}")
            print(f"Attempts: {outcome.attempts_used}")
            print(f"Engagement: {outcome.engagement_level:.2f}")
            
            # Update student
            student = system.process_learning_outcome(student, question, strategy, outcome)
            print(f"Updated Skill Level: {student.skill_level:.2f}")
        
        # End session
        summary = system.end_session()
        print(f"\n=== Session Summary ===")
        print(f"Success Rate: {summary['success_rate']:.2%}")
        print(f"Total Reward: {summary['total_reward']:.2f}")
        print(f"Average Engagement: {summary['avg_engagement']:.2f}")


if __name__ == "__main__":
    main()