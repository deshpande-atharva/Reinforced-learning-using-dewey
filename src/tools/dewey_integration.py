"""
Integration tools for Dewey Framework
"""

import requests
import json
from typing import List, Dict, Optional
import logging
from datetime import datetime

logger = logging.getLogger(__name__)

class DeweyConnector:
    """Connector for Dewey Framework APIs"""
    
    def __init__(self, api_key: str, base_url: str = "https://api.dewey.ai"):
        self.api_key = api_key
        self.base_url = base_url
        self.headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json"
        }
        self.session = requests.Session()
        self.session.headers.update(self.headers)
    
    def fetch_questions(self, topic: str, difficulty: Optional[str] = None,
                       limit: int = 50) -> List[Dict]:
        """Fetch questions from Dewey question bank"""
        endpoint = f"{self.base_url}/questions"
        params = {
            "topic": topic,
            "limit": limit
        }
        
        if difficulty:
            params["difficulty"] = difficulty
        
        try:
            response = self.session.get(endpoint, params=params)
            response.raise_for_status()
            return response.json()["questions"]
        except requests.exceptions.RequestException as e:
            logger.error(f"Error fetching questions: {e}")
            return []
    
    def submit_learning_outcome(self, outcome_data: Dict) -> bool:
        """Submit learning outcome back to Dewey"""
        endpoint = f"{self.base_url}/outcomes"
        
        try:
            response = self.session.post(endpoint, json=outcome_data)
            response.raise_for_status()
            logger.info(f"Outcome submitted successfully: {outcome_data['outcome_id']}")
            return True
        except requests.exceptions.RequestException as e:
            logger.error(f"Error submitting outcome: {e}")
            return False
    
    def get_student_profile(self, student_id: str) -> Optional[Dict]:
        """Fetch student profile from Dewey"""
        endpoint = f"{self.base_url}/students/{student_id}"
        
        try:
            response = self.session.get(endpoint)
            response.raise_for_status()
            return response.json()
        except requests.exceptions.RequestException as e:
            logger.error(f"Error fetching student profile: {e}")
            return None
    
    def update_student_progress(self, student_id: str, progress_data: Dict) -> bool:
        """Update student progress in Dewey"""
        endpoint = f"{self.base_url}/students/{student_id}/progress"
        
        try:
            response = self.session.patch(endpoint, json=progress_data)
            response.raise_for_status()
            logger.info(f"Student progress updated: {student_id}")
            return True
        except requests.exceptions.RequestException as e:
            logger.error(f"Error updating student progress: {e}")
            return False
    
    def get_curriculum_recommendations(self, student_id: str, 
                                     subject: str) -> List[Dict]:
        """Get curriculum recommendations for student"""
        endpoint = f"{self.base_url}/recommendations"
        params = {
            "student_id": student_id,
            "subject": subject
        }
        
        try:
            response = self.session.get(endpoint, params=params)
            response.raise_for_status()
            return response.json()["recommendations"]
        except requests.exceptions.RequestException as e:
            logger.error(f"Error fetching recommendations: {e}")
            return []
    
    def sync_session_data(self, session_data: Dict) -> bool:
        """Sync entire session data with Dewey"""
        endpoint = f"{self.base_url}/sessions"
        
        # Format session data
        formatted_data = {
            "session_id": session_data["session_id"],
            "student_id": session_data["student_id"],
            "start_time": session_data["start_time"].isoformat(),
            "end_time": session_data["end_time"].isoformat() if session_data.get("end_time") else None,
            "questions": [
                {
                    "question_id": q["question"].question_id,
                    "timestamp": q["timestamp"].isoformat(),
                    "strategy": q["strategy"]
                }
                for q in session_data["questions"]
            ],
            "outcomes": [
                {
                    "question_id": o.question.question_id,
                    "correct": o.correct,
                    "attempts": o.attempts_used,
                    "time_spent": o.time_spent,
                    "confidence_after": o.confidence_after,
                    "engagement": o.engagement_level
                }
                for o in session_data["outcomes"]
            ],
            "total_reward": session_data["total_reward"]
        }
        
        try:
            response = self.session.post(endpoint, json=formatted_data)
            response.raise_for_status()
            logger.info(f"Session synced successfully: {session_data['session_id']}")
            return True
        except requests.exceptions.RequestException as e:
            logger.error(f"Error syncing session: {e}")
            return False
    
    def get_benchmark_data(self, topic: str, skill_level: float) -> Dict:
        """Get benchmark performance data"""
        endpoint = f"{self.base_url}/benchmarks"
        params = {
            "topic": topic,
            "skill_level": round(skill_level, 2)
        }
        
        try:
            response = self.session.get(endpoint, params=params)
            response.raise_for_status()
            return response.json()
        except requests.exceptions.RequestException as e:
            logger.error(f"Error fetching benchmark data: {e}")
            return {
                "avg_success_rate": 0.7,
                "avg_time_per_question": 60,
                "sample_size": 0
            }

class DeweyQuestionAdapter:
    """Adapter to convert between Dewey and local question formats"""
    
    @staticmethod
    def from_dewey_format(dewey_question: Dict) -> Dict:
        """Convert Dewey question to local format"""
        return {
            "question_id": dewey_question.get("id"),
            "content": dewey_question.get("text"),
            "topic": dewey_question.get("subject"),
            "subtopic": dewey_question.get("topic"),
            "difficulty": dewey_question.get("difficulty_level"),
            "question_type": dewey_question.get("type", "multiple_choice"),
            "estimated_time": dewey_question.get("estimated_seconds", 60),
            "prerequisites": dewey_question.get("prerequisites", []),
            "learning_objectives": dewey_question.get("objectives", []),
            "hints": dewey_question.get("hints", []),
            "detailed_solution": dewey_question.get("solution")
        }
    
    @staticmethod
    def to_dewey_format(local_question: Dict) -> Dict:
        """Convert local question to Dewey format"""
        return {
            "id": local_question.get("question_id"),
            "text": local_question.get("content"),
            "subject": local_question.get("topic"),
            "topic": local_question.get("subtopic"),
            "difficulty_level": local_question.get("difficulty"),
            "type": local_question.get("question_type"),
            "estimated_seconds": local_question.get("estimated_time"),
            "prerequisites": local_question.get("prerequisites", []),
            "objectives": local_question.get("learning_objectives", []),
            "hints": local_question.get("hints", []),
            "solution": local_question.get("detailed_solution")
        }

class MockDeweyConnector(DeweyConnector):
    """Mock connector for testing without actual API"""
    
    def __init__(self):
        # Initialize without API key for testing
        self.api_key = "mock_key"
        self.base_url = "mock://api.dewey.ai"
        logger.info("Using Mock Dewey Connector for testing")
    
    def fetch_questions(self, topic: str, difficulty: Optional[str] = None,
                       limit: int = 50) -> List[Dict]:
        """Return mock questions"""
        mock_questions = []
        for i in range(min(limit, 10)):
            mock_questions.append({
                "id": f"DEWEY_Q_{topic}_{i:03d}",
                "text": f"Mock question about {topic} - {i}",
                "subject": topic,
                "topic": f"{topic}_subtopic",
                "difficulty_level": difficulty or "medium",
                "type": "multiple_choice",
                "estimated_seconds": 60,
                "prerequisites": [],
                "objectives": [f"Learn {topic} concept {i}"],
                "hints": ["Think about the basics", "Consider the formula"],
                "solution": f"The answer involves {topic} principles"
            })
        return mock_questions
    
    def submit_learning_outcome(self, outcome_data: Dict) -> bool:
        """Mock outcome submission"""
        logger.info(f"Mock: Outcome submitted - {outcome_data}")
        return True
    
    def get_student_profile(self, student_id: str) -> Optional[Dict]:
        """Return mock student profile"""
        return {
            "student_id": student_id,
            "name": f"Mock Student {student_id}",
            "grade_level": 10,
            "skill_level": 0.6,
            "learning_style": "visual",
            "topics_mastered": ["algebra", "basic_geometry"],
            "total_sessions": 25,
            "avg_session_length": 45
        }
    
    def update_student_progress(self, student_id: str, progress_data: Dict) -> bool:
        """Mock progress update"""
        logger.info(f"Mock: Progress updated for {student_id} - {progress_data}")
        return True
    
    def sync_session_data(self, session_data: Dict) -> bool:
        """Mock session sync"""
        logger.info(f"Mock: Session synced - {session_data['session_id']}")
        return True