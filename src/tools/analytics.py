"""
Analytics Engine for comprehensive performance analysis
"""

import numpy as np
import pandas as pd
from scipy import stats
from typing import List, Dict, Tuple, Optional
from datetime import datetime, timedelta
import json
import logging

logger = logging.getLogger(__name__)

class AnalyticsEngine:
    """Advanced analytics for learning outcomes"""
    
    def __init__(self):
        self.session_data = []
        self.student_data = {}
        self.question_performance = {}
        
    def add_session(self, session: Dict):
        """Add session data for analysis"""
        self.session_data.append(session)
        
        # Update student data
        student_id = session['student_id']
        if student_id not in self.student_data:
            self.student_data[student_id] = []
        self.student_data[student_id].append(session)
        
        # Update question performance
        for outcome in session.get('outcomes', []):
            q_id = outcome.question.question_id
            if q_id not in self.question_performance:
                self.question_performance[q_id] = []
            self.question_performance[q_id].append(outcome)
    
    def calculate_learning_gains(self, student_id: str) -> Dict[str, float]:
        """Calculate learning gains for a student"""
        if student_id not in self.student_data:
            return {}
        
        sessions = self.student_data[student_id]
        if len(sessions) < 2:
            return {}
        
        # Sort by timestamp
        sessions.sort(key=lambda x: x['start_time'])
        
        # Calculate gains
        first_session = sessions[0]
        last_session = sessions[-1]
        
        first_success_rate = sum(1 for o in first_session['outcomes'] if o.correct) / len(first_session['outcomes'])
        last_success_rate = sum(1 for o in last_session['outcomes'] if o.correct) / len(last_session['outcomes'])
        
        first_avg_time = np.mean([o.time_spent for o in first_session['outcomes']])
        last_avg_time = np.mean([o.time_spent for o in last_session['outcomes']])
        
        gains = {
            'success_rate_gain': last_success_rate - first_success_rate,
            'time_efficiency_gain': (first_avg_time - last_avg_time) / first_avg_time,
            'confidence_gain': np.mean([o.confidence_after - o.confidence_before 
                                      for o in last_session['outcomes']]),
            'total_sessions': len(sessions),
            'total_questions': sum(len(s['outcomes']) for s in sessions)
        }
        
        return gains
    
    def identify_struggling_topics(self, student_id: str, threshold: float = 0.5) -> List[str]:
        """Identify topics where student is struggling"""
        if student_id not in self.student_data:
            return []
        
        topic_performance = {}
        
        for session in self.student_data[student_id]:
            for outcome in session['outcomes']:
                topic = outcome.question.topic
                if topic not in topic_performance:
                    topic_performance[topic] = []
                topic_performance[topic].append(1 if outcome.correct else 0)
        
        struggling_topics = []
        for topic, results in topic_performance.items():
            if len(results) >= 3:  # Minimum attempts
                success_rate = np.mean(results)
                if success_rate < threshold:
                    struggling_topics.append(topic)
        
        return struggling_topics
    
    def calculate_optimal_difficulty(self, student_id: str) -> float:
        """Calculate optimal difficulty level for student"""
        if student_id not in self.student_data:
            return 0.5  # Default medium
        
        # Analyze performance at different difficulty levels
        difficulty_performance = {}
        
        for session in self.student_data[student_id]:
            for outcome in session['outcomes']:
                diff = outcome.question.difficulty_value
                # Bucket difficulties
                diff_bucket = round(diff * 10) / 10
                
                if diff_bucket not in difficulty_performance:
                    difficulty_performance[diff_bucket] = {
                        'correct': 0,
                        'total': 0,
                        'engagement': []
                    }
                
                difficulty_performance[diff_bucket]['total'] += 1
                if outcome.correct:
                    difficulty_performance[diff_bucket]['correct'] += 1
                difficulty_performance[diff_bucket]['engagement'].append(outcome.engagement_level)
        
        # Find difficulty with best engagement and ~70-80% success rate
        best_difficulty = 0.5
        best_score = 0
        
        for diff, perf in difficulty_performance.items():
            if perf['total'] >= 5:  # Minimum sample size
                success_rate = perf['correct'] / perf['total']
                avg_engagement = np.mean(perf['engagement'])
                
                # Score based on ideal success rate (0.75) and engagement
                score = (1 - abs(success_rate - 0.75)) * avg_engagement
                
                if score > best_score:
                    best_score = score
                    best_difficulty = diff
        
        return best_difficulty
    
    def predict_dropout_risk(self, student_id: str) -> Tuple[float, Dict[str, float]]:
        """Predict risk of student dropout"""
        if student_id not in self.student_data:
            return 0.5, {}
        
        sessions = self.student_data[student_id]
        if len(sessions) < 3:
            return 0.5, {}  # Not enough data
        
        # Calculate risk factors
        risk_factors = {}
        
        # 1. Declining performance
        recent_sessions = sessions[-3:]
        success_rates = [sum(1 for o in s['outcomes'] if o.correct) / len(s['outcomes']) 
                        for s in recent_sessions]
        
        if len(success_rates) >= 2:
            performance_trend = np.polyfit(range(len(success_rates)), success_rates, 1)[0]
            risk_factors['declining_performance'] = max(0, -performance_trend * 10)
        
        # 2. High frustration
        recent_frustration = []
        for session in recent_sessions:
            frustrations = [o.frustration_level for o in session['outcomes']]
            recent_frustration.extend(frustrations)
        
        avg_frustration = np.mean(recent_frustration)
        risk_factors['high_frustration'] = avg_frustration
        
        # 3. Low engagement
        recent_engagement = []
        for session in recent_sessions:
            engagements = [o.engagement_level for o in session['outcomes']]
            recent_engagement.extend(engagements)
        
        avg_engagement = np.mean(recent_engagement)
        risk_factors['low_engagement'] = 1 - avg_engagement
        
        # 4. Session frequency decline
        if len(sessions) >= 5:
            session_gaps = []
            for i in range(1, len(sessions)):
                gap = (sessions[i]['start_time'] - sessions[i-1]['start_time']).days
                session_gaps.append(gap)
            
            recent_gap = np.mean(session_gaps[-2:]) if len(session_gaps) >= 2 else 7
            historical_gap = np.mean(session_gaps[:-2]) if len(session_gaps) > 2 else 7
            
            if historical_gap > 0:
                frequency_decline = max(0, (recent_gap - historical_gap) / historical_gap)
                risk_factors['frequency_decline'] = min(1, frequency_decline)
        
        # Calculate overall risk
        weights = {
            'declining_performance': 0.3,
            'high_frustration': 0.25,
            'low_engagement': 0.25,
            'frequency_decline': 0.2
        }
        
        total_risk = sum(risk_factors.get(factor, 0) * weight 
                        for factor, weight in weights.items())
        
        return min(1.0, total_risk), risk_factors
    
    def generate_performance_report(self, student_id: str) -> Dict:
        """Generate comprehensive performance report"""
        if student_id not in self.student_data:
            return {"error": "No data for student"}
        
        sessions = self.student_data[student_id]
        
        # Overall metrics
        all_outcomes = []
        for session in sessions:
            all_outcomes.extend(session['outcomes'])
        
        total_questions = len(all_outcomes)
        correct_answers = sum(1 for o in all_outcomes if o.correct)
        
        # Time analysis
        total_time = sum(o.time_spent for o in all_outcomes) / 60  # minutes
        avg_time_per_question = total_time / total_questions * 60  # seconds
        
        # Topic performance
        topic_stats = {}
        for outcome in all_outcomes:
            topic = outcome.question.topic
            if topic not in topic_stats:
                topic_stats[topic] = {
                    'attempts': 0,
                    'correct': 0,
                    'avg_time': [],
                    'avg_confidence': []
                }
            
            topic_stats[topic]['attempts'] += 1
            if outcome.correct:
                topic_stats[topic]['correct'] += 1
            topic_stats[topic]['avg_time'].append(outcome.time_spent)
            topic_stats[topic]['avg_confidence'].append(outcome.confidence_after)
        
        # Calculate topic summaries
        for topic, stats in topic_stats.items():
            stats['success_rate'] = stats['correct'] / stats['attempts']
            stats['avg_time'] = np.mean(stats['avg_time'])
            stats['avg_confidence'] = np.mean(stats['avg_confidence'])
            # Remove lists for JSON serialization
            del stats['avg_time']
            del stats['avg_confidence']
        
        # Learning trajectory
        trajectory = []
        cumulative_correct = 0
        cumulative_total = 0
        
        for i, session in enumerate(sessions):
            session_correct = sum(1 for o in session['outcomes'] if o.correct)
            session_total = len(session['outcomes'])
            
            cumulative_correct += session_correct
            cumulative_total += session_total
            
            trajectory.append({
                'session_num': i + 1,
                'date': session['start_time'].isoformat(),
                'success_rate': session_correct / session_total if session_total > 0 else 0,
                'cumulative_success_rate': cumulative_correct / cumulative_total
            })
        
        # Strengths and weaknesses
        sorted_topics = sorted(topic_stats.items(), 
                             key=lambda x: x[1]['success_rate'], 
                             reverse=True)
        
        strengths = [t[0] for t in sorted_topics[:3] if t[1]['success_rate'] > 0.7]
        weaknesses = [t[0] for t in sorted_topics[-3:] if t[1]['success_rate'] < 0.5]
        
        # Generate report
        report = {
            'student_id': student_id,
            'report_date': datetime.now().isoformat(),
            'summary': {
                'total_sessions': len(sessions),
                'total_questions': total_questions,
                'correct_answers': correct_answers,
                'overall_success_rate': correct_answers / total_questions,
                'total_study_time_minutes': total_time,
                'avg_time_per_question_seconds': avg_time_per_question
            },
            'topic_performance': topic_stats,
            'learning_trajectory': trajectory,
            'strengths': strengths,
            'areas_for_improvement': weaknesses,
            'optimal_difficulty': self.calculate_optimal_difficulty(student_id),
            'learning_gains': self.calculate_learning_gains(student_id),
            'dropout_risk': self.predict_dropout_risk(student_id)[0]
        }
        
        return report
    
    def compare_strategies(self) -> Dict[str, Dict]:
        """Compare effectiveness of different presentation strategies"""
        strategy_outcomes = {}
        
        for session in self.session_data:
            for i, outcome in enumerate(session['outcomes']):
                if i < len(session['questions']):
                    strategy = session['questions'][i]['strategy']
                    strategy_key = f"{strategy[0]}_{strategy[1]}"
                    
                    if strategy_key not in strategy_outcomes:
                        strategy_outcomes[strategy_key] = {
                            'correct': 0,
                            'total': 0,
                            'engagement': [],
                            'time': [],
                            'confidence_gain': []
                        }
                    
                    strategy_outcomes[strategy_key]['total'] += 1
                    if outcome.correct:
                        strategy_outcomes[strategy_key]['correct'] += 1
                    strategy_outcomes[strategy_key]['engagement'].append(outcome.engagement_level)
                    strategy_outcomes[strategy_key]['time'].append(outcome.time_spent)
                    strategy_outcomes[strategy_key]['confidence_gain'].append(
                        outcome.confidence_after - outcome.confidence_before
                    )
        
        # Calculate statistics
        strategy_stats = {}
        for strategy, data in strategy_outcomes.items():
            if data['total'] >= 10:  # Minimum sample size
                strategy_stats[strategy] = {
                    'success_rate': data['correct'] / data['total'],
                    'avg_engagement': np.mean(data['engagement']),
                    'avg_time': np.mean(data['time']),
                    'avg_confidence_gain': np.mean(data['confidence_gain']),
                    'sample_size': data['total'],
                    'std_success': np.std([1 if i < data['correct'] else 0 
                                         for i in range(data['total'])])
                }
        
        return strategy_stats
    
    def perform_ab_test(self, strategy_a: str, strategy_b: str, 
                       metric: str = 'success_rate') -> Dict:
        """Perform A/B test between two strategies"""
        strategy_stats = self.compare_strategies()
        
        if strategy_a not in strategy_stats or strategy_b not in strategy_stats:
            return {"error": "Insufficient data for one or both strategies"}
        
        stats_a = strategy_stats[strategy_a]
        stats_b = strategy_stats[strategy_b]
        
        # Perform appropriate statistical test based on metric
        if metric == 'success_rate':
            # Use proportion z-test
            n_a = stats_a['sample_size']
            n_b = stats_b['sample_size']
            p_a = stats_a['success_rate']
            p_b = stats_b['success_rate']
            
            # Pooled proportion
            p_pool = (p_a * n_a + p_b * n_b) / (n_a + n_b)
            se = np.sqrt(p_pool * (1 - p_pool) * (1/n_a + 1/n_b))
            
            z_score = (p_a - p_b) / se
            p_value = 2 * (1 - stats.norm.cdf(abs(z_score)))
            
            effect_size = p_a - p_b
            
        else:
            # Use t-test for continuous metrics
            # This is simplified - in reality, we'd need the raw data
            mean_a = stats_a[f'avg_{metric}']
            mean_b = stats_b[f'avg_{metric}']
            
            # Approximate t-test
            se_a = stats_a.get(f'std_{metric}', 0.1) / np.sqrt(stats_a['sample_size'])
            se_b = stats_b.get(f'std_{metric}', 0.1) / np.sqrt(stats_b['sample_size'])
            se_diff = np.sqrt(se_a**2 + se_b**2)
            
            t_score = (mean_a - mean_b) / se_diff
            df = stats_a['sample_size'] + stats_b['sample_size'] - 2
            p_value = 2 * (1 - stats.t.cdf(abs(t_score), df))
            
            effect_size = mean_a - mean_b
        
        return {
            'strategy_a': {
                'name': strategy_a,
                'value': stats_a[metric],
                'sample_size': stats_a['sample_size']
            },
            'strategy_b': {
                'name': strategy_b,
                'value': stats_b[metric],
                'sample_size': stats_b['sample_size']
            },
            'effect_size': effect_size,
            'p_value': p_value,
            'significant': p_value < 0.05,
            'recommendation': strategy_a if effect_size > 0 else strategy_b
        }
    
    def export_analytics(self, filepath: str):
        """Export all analytics data"""
        export_data = {
            'export_date': datetime.now().isoformat(),
            'total_sessions': len(self.session_data),
            'total_students': len(self.student_data),
            'strategy_comparison': self.compare_strategies(),
            'student_reports': {}
        }
        
        # Add individual student reports
        for student_id in self.student_data:
            export_data['student_reports'][student_id] = self.generate_performance_report(student_id)
        
        with open(filepath, 'w') as f:
            json.dump(export_data, f, indent=2, default=str)
        
        logger.info(f"Analytics exported to {filepath}")