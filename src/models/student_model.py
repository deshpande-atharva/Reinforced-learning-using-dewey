"""
Student Model and Question Bank for Dewey Framework
"""

from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple
from datetime import datetime
import numpy as np
import json
from enum import Enum

class LearningStyle(Enum):
    VISUAL = "visual"
    VERBAL = "verbal"
    KINESTHETIC = "kinesthetic"
    READING_WRITING = "reading_writing"

class DifficultyLevel(Enum):
    VERY_EASY = "very_easy"
    EASY = "easy"
    MEDIUM = "medium"
    HARD = "hard"
    VERY_HARD = "very_hard"
    
    @property
    def numeric_value(self) -> float:
        mapping = {
            DifficultyLevel.VERY_EASY: 0.1,
            DifficultyLevel.EASY: 0.3,
            DifficultyLevel.MEDIUM: 0.5,
            DifficultyLevel.HARD: 0.7,
            DifficultyLevel.VERY_HARD: 0.9
        }
        return mapping[self]

@dataclass
class StudentProfile:
    """Comprehensive student profile for adaptive learning"""
    
    # Basic info (required fields first)
    student_id: str
    name: str
    grade_level: int
    
    # Skill metrics
    skill_level: float  # 0.0 to 1.0
    
    # Performance metrics
    recent_performance: float  # Rolling average
    
    # Fields with defaults must come after fields without defaults
    skill_by_topic: Dict[str, float] = field(default_factory=dict)
    performance_history: List[float] = field(default_factory=list)
    
    # Psychological metrics
    frustration_level: float = 0.3
    engagement_score: float = 0.7
    confidence_level: float = 0.5
    motivation_score: float = 0.7
    
    # Learning preferences
    learning_style: LearningStyle = LearningStyle.VISUAL
    preferred_difficulty_offset: float = 0.0  # Some students prefer harder/easier
    preferred_session_length: int = 10
    
    # Progress tracking
    topics_mastered: List[str] = field(default_factory=list)
    topics_in_progress: List[str] = field(default_factory=list)
    total_questions_attempted: int = 0
    total_questions_correct: int = 0
    
    # Time tracking
    study_time_today: float = 0.0  # minutes
    total_study_time: float = 0.0  # minutes
    streak_days: int = 0
    last_active: Optional[datetime] = None
    
    def to_state_dict(self) -> Dict[str, float]:
        """Convert to state dictionary for RL agents"""
        return {
            'skill_level': self.skill_level,
            'recent_performance': self.recent_performance,
            'frustration_level': self.frustration_level,
            'engagement_score': self.engagement_score,
            'confidence_level': self.confidence_level,
            'motivation_score': self.motivation_score,
            'questions_attempted_normalized': min(self.total_questions_attempted / 1000, 1.0),
            'success_rate': self.total_questions_correct / max(self.total_questions_attempted, 1),
            'study_time_normalized': min(self.study_time_today / 120, 1.0)  # 2 hours max
        }
    
    def to_context_vector(self) -> np.ndarray:
        """Convert to context vector for contextual bandits"""
        return np.array([
            self.skill_level,
            self.recent_performance,
            self.engagement_score,
            self.confidence_level,
            1.0 - self.frustration_level,  # Inverse frustration
            self.motivation_score,
            self.study_time_today / 60.0,  # Hours
            min(self.streak_days / 30.0, 1.0),  # Normalized streak
            len(self.topics_mastered) / 20.0  # Assume ~20 topics total
        ])
    
    def update_performance(self, correct: bool, question_difficulty: float):
        """Update performance metrics"""
        # Update history
        performance = 1.0 if correct else 0.0
        self.performance_history.append(performance)
        
        # Keep only recent history
        if len(self.performance_history) > 20:
            self.performance_history = self.performance_history[-20:]
        
        # Update rolling average
        self.recent_performance = np.mean(self.performance_history[-5:])
        
        # Update totals
        self.total_questions_attempted += 1
        if correct:
            self.total_questions_correct += 1
        
        # Update skill level
        if correct:
            skill_gain = 0.02 * (1 + question_difficulty)
            self.skill_level = min(1.0, self.skill_level + skill_gain)
        else:
            skill_loss = 0.01
            self.skill_level = max(0.0, self.skill_level - skill_loss)
    
    def to_json(self) -> str:
        """Serialize to JSON"""
        data = {
            'student_id': self.student_id,
            'name': self.name,
            'grade_level': self.grade_level,
            'skill_level': self.skill_level,
            'skill_by_topic': self.skill_by_topic,
            'recent_performance': self.recent_performance,
            'performance_history': self.performance_history,
            'frustration_level': self.frustration_level,
            'engagement_score': self.engagement_score,
            'confidence_level': self.confidence_level,
            'motivation_score': self.motivation_score,
            'learning_style': self.learning_style.value,
            'preferred_difficulty_offset': self.preferred_difficulty_offset,
            'preferred_session_length': self.preferred_session_length,
            'topics_mastered': self.topics_mastered,
            'topics_in_progress': self.topics_in_progress,
            'total_questions_attempted': self.total_questions_attempted,
            'total_questions_correct': self.total_questions_correct,
            'study_time_today': self.study_time_today,
            'total_study_time': self.total_study_time,
            'streak_days': self.streak_days,
            'last_active': self.last_active.isoformat() if self.last_active else None
        }
        return json.dumps(data, indent=2)
    
    @classmethod
    def from_json(cls, json_str: str) -> 'StudentProfile':
        """Deserialize from JSON"""
        data = json.loads(json_str)
        
        # Convert learning style
        data['learning_style'] = LearningStyle(data['learning_style'])
        
        # Convert datetime
        if data['last_active']:
            data['last_active'] = datetime.fromisoformat(data['last_active'])
        
        return cls(**data)

@dataclass
class Question:
    """Question model for adaptive learning system"""
    
    question_id: str
    content: str
    topic: str
    subtopic: Optional[str] = None
    
    difficulty: DifficultyLevel = DifficultyLevel.MEDIUM
    question_type: str = "multiple_choice"  # multiple_choice, open_ended, interactive
    
    # Time and attempt estimates
    estimated_time: float = 60.0  # seconds
    max_attempts: int = 3
    
    # Educational metadata
    prerequisites: List[str] = field(default_factory=list)
    learning_objectives: List[str] = field(default_factory=list)
    skills_tested: List[str] = field(default_factory=list)
    
    # Hints and scaffolding
    hints: List[str] = field(default_factory=list)
    detailed_solution: Optional[str] = None
    
    # Content variations
    visual_aid_url: Optional[str] = None
    interactive_component: Optional[str] = None
    
    # Performance tracking
    total_attempts: int = 0
    total_correct: int = 0
    average_time_spent: float = 0.0
    
    @property
    def success_rate(self) -> float:
        """Calculate historical success rate"""
        if self.total_attempts == 0:
            return 0.5  # Default for new questions
        return self.total_correct / self.total_attempts
    
    @property
    def difficulty_value(self) -> float:
        """Get numeric difficulty value"""
        return self.difficulty.numeric_value
    
    def update_statistics(self, correct: bool, time_spent: float):
        """Update question performance statistics"""
        self.total_attempts += 1
        if correct:
            self.total_correct += 1
        
        # Update average time with exponential moving average
        if self.average_time_spent == 0:
            self.average_time_spent = time_spent
        else:
            self.average_time_spent = 0.9 * self.average_time_spent + 0.1 * time_spent
    
    def is_appropriate_for_student(self, student: StudentProfile) -> bool:
        """Check if question is appropriate for student's level"""
        # Check prerequisites
        for prereq in self.prerequisites:
            if prereq not in student.topics_mastered:
                return False
        
        # Check difficulty match
        difficulty_diff = abs(self.difficulty_value - student.skill_level)
        if difficulty_diff > 0.4:  # Too easy or too hard
            return False
        
        return True
    
    def to_dict(self) -> Dict:
        """Convert to dictionary"""
        return {
            'question_id': self.question_id,
            'content': self.content,
            'topic': self.topic,
            'subtopic': self.subtopic,
            'difficulty': self.difficulty.value,
            'question_type': self.question_type,
            'estimated_time': self.estimated_time,
            'prerequisites': self.prerequisites,
            'learning_objectives': self.learning_objectives,
            'success_rate': self.success_rate,
            'total_attempts': self.total_attempts
        }

@dataclass
class LearningOutcome:
    """Detailed outcome of a learning interaction"""
    
    question: Question
    student_id: str
    timestamp: datetime
    
    # Performance metrics
    correct: bool
    attempts_used: int
    time_spent: float  # seconds
    
    # Interaction details
    hints_used: List[int] = field(default_factory=list)  # Which hints were used
    hint_effectiveness: float = 0.0  # How much hints helped
    
    # Psychological metrics
    confidence_before: float = 0.5
    confidence_after: float = 0.5
    frustration_level: float = 0.0
    engagement_level: float = 0.7
    
    # Learning metrics
    knowledge_gain: float = 0.0
    misconceptions_identified: List[str] = field(default_factory=list)
    
    def calculate_reward(self) -> float:
        """Calculate reward for RL agents"""
        # Base reward
        reward = 1.0 if self.correct else -0.3
        
        # Efficiency bonus
        if self.correct and self.attempts_used == 1:
            reward += 0.3
        
        # Time efficiency
        expected_time = self.question.estimated_time
        if self.time_spent < expected_time * 0.5 and self.correct:
            reward += 0.2
        elif self.time_spent > expected_time * 2:
            reward -= 0.1
        
        # Engagement bonus
        if self.engagement_level > 0.8:
            reward += 0.2
        
        # Confidence improvement
        confidence_gain = self.confidence_after - self.confidence_before
        reward += 0.1 * confidence_gain
        
        # Frustration penalty
        reward -= 0.5 * self.frustration_level
        
        return reward

class QuestionBank:
    """Manages the question database"""
    
    def __init__(self):
        self.questions: Dict[str, Question] = {}
        self.questions_by_topic: Dict[str, List[str]] = {}
        self.questions_by_difficulty: Dict[str, List[str]] = {}
        
    def add_question(self, question: Question):
        """Add a question to the bank"""
        self.questions[question.question_id] = question
        
        # Index by topic
        if question.topic not in self.questions_by_topic:
            self.questions_by_topic[question.topic] = []
        self.questions_by_topic[question.topic].append(question.question_id)
        
        # Index by difficulty
        diff_key = question.difficulty.value
        if diff_key not in self.questions_by_difficulty:
            self.questions_by_difficulty[diff_key] = []
        self.questions_by_difficulty[diff_key].append(question.question_id)
    
    def get_questions_for_student(self, student: StudentProfile, 
                                 topic: Optional[str] = None,
                                 n_questions: int = 10) -> List[Question]:
        """Get appropriate questions for a student"""
        candidates = []
        
        # Filter by topic if specified
        if topic:
            question_ids = self.questions_by_topic.get(topic, [])
        else:
            question_ids = list(self.questions.keys())
        
        # Filter appropriate questions
        for q_id in question_ids:
            question = self.questions[q_id]
            if question.is_appropriate_for_student(student):
                candidates.append(question)
        
        # Sort by appropriateness (skill match)
        candidates.sort(key=lambda q: abs(q.difficulty_value - student.skill_level))
        
        return candidates[:n_questions]
    
    def get_all_questions(self) -> List[Question]:
        """Get all questions"""
        return list(self.questions.values())
    
    def save(self, filepath: str):
        """Save question bank to file"""
        data = {
            'questions': [q.to_dict() for q in self.questions.values()]
        }
        with open(filepath, 'w') as f:
            json.dump(data, f, indent=2)
    
    def load(self, filepath: str):
        """Load question bank from file"""
        with open(filepath, 'r') as f:
            data = json.load(f)
        
        self.questions.clear()
        self.questions_by_topic.clear()
        self.questions_by_difficulty.clear()
        
        for q_data in data['questions']:
            # Convert difficulty string to enum
            q_data['difficulty'] = DifficultyLevel(q_data['difficulty'])
            
            # Create question (only include fields that Question expects)
            question_fields = {
                'question_id', 'content', 'topic', 'subtopic', 'difficulty',
                'question_type', 'estimated_time', 'prerequisites', 'learning_objectives'
            }
            filtered_data = {k: v for k, v in q_data.items() if k in question_fields}
            
            question = Question(**filtered_data)
            self.add_question(question)