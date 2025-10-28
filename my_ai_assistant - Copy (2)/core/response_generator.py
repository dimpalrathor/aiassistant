import random
from typing import List, Dict, Any, Tuple
import re
import logging
from models.fine_tuned_model import FineTunedModel

class ResponseGenerator:
    def __init__(self, config: Any):
        self.config = config
        self.conversation_history = []
        self.logger = logging.getLogger(__name__)
        
        # Initialize fine-tuned model if enabled
        self.fine_tuned_model = None
        if config.USE_FINE_TUNED_MODEL:
            self.fine_tuned_model = FineTunedModel(config.FINE_TUNED_MODEL_PATH)
    
    def generate_answer(self, question: str, context: str, conversation_history: List = None) -> str:
        """Generate smart answer using fine-tuned model if available"""
        
        self.logger.info(f"Generating answer for: '{question}'")
        
        if not context or context.strip() == "":
            self.logger.info("No context available for answer generation")
            return self.config.RESPONSE_TEMPLATES["no_data"]
        
        # Update conversation history
        if conversation_history is not None:
            self.conversation_history = conversation_history[-5:]
        
        # Extract candidate answers from context
        candidate_answers = self._extract_candidate_answers(context, question)
        
        # Use fine-tuned model to rank answers if available
        if self.fine_tuned_model and self.fine_tuned_model.model is not None:
            ranked_answers = self.fine_tuned_model.predict(question, candidate_answers)
            self.logger.info(f"Fine-tuned model ranked {len(ranked_answers)} answers")
        else:
            # Fallback to basic ranking
            ranked_answers = self._basic_rank_answers(question, candidate_answers)
            self.logger.info(f"Basic ranking used for {len(ranked_answers)} answers")
        
        # Generate response based on ranked answers
        return self._generate_ranked_response(question, ranked_answers)
    
    def _extract_candidate_answers(self, context: str, question: str) -> List[str]:
        """Extract potential answers from context"""
        candidate_answers = []
        lines = [line.strip() for line in context.split('\n') if line.strip()]
        
        for line in lines:
            # Skip questions and very short lines
            if any(keyword in line.lower() for keyword in self.config.QUESTION_KEYWORDS):
                continue
            
            if len(line) < 10:
                continue
            
            # Clean and extract content
            cleaned = self._clean_content(line)
            if cleaned and len(cleaned) > 10:
                candidate_answers.append(cleaned)
        
        # Remove duplicates while preserving order
        seen = set()
        unique_answers = []
        for answer in candidate_answers:
            if answer not in seen:
                seen.add(answer)
                unique_answers.append(answer)
        
        self.logger.info(f"Extracted {len(unique_answers)} candidate answers")
        return unique_answers
    
    def _basic_rank_answers(self, question: str, answers: List[str]) -> List[Tuple[str, float]]:
        """Basic ranking based on word overlap and content quality"""
        scored_answers = []
        question_words = set(question.lower().split())
        
        for answer in answers:
            score = 0.0
            
            # Word overlap score
            answer_words = set(answer.lower().split())
            common_words = question_words.intersection(answer_words)
            overlap_score = len(common_words) / max(len(question_words), 1)
            score += overlap_score * 0.6
            
            # Content quality score (longer, substantive answers are better)
            length_score = min(len(answer) / 200, 1.0)  # Normalize by length
            score += length_score * 0.4
            
            # Boost score for answer-like content
            if any(keyword in answer.lower() for keyword in self.config.ANSWER_KEYWORDS):
                score += 0.2
            
            scored_answers.append((answer, min(score, 1.0)))
        
        return sorted(scored_answers, key=lambda x: x[1], reverse=True)
    
    def _clean_content(self, text: str) -> str:
        """Clean and extract the main content from text"""
        # Remove metadata prefixes
        cleaned = re.sub(r'^[^:]*answer[^:]*:\s*', '', text, flags=re.IGNORECASE)
        cleaned = re.sub(r'^[^:]*content[^:]*:\s*', '', cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r'^[^:]*explanation[^:]*:\s*', '', cleaned, flags=re.IGNORECASE)
        
        # Remove item metadata
        cleaned = re.sub(r'\[[^\]]*\]\s*', '', cleaned)
        
        return cleaned.strip()
    
    def _generate_ranked_response(self, question: str, ranked_answers: List[Tuple[str, float]]) -> str:
        """Generate response using ranked answers"""
        if not ranked_answers:
            return self.config.RESPONSE_TEMPLATES["no_data"]
        
        # Filter answers with reasonable scores
        good_answers = [answer for answer, score in ranked_answers if score > 0.3]
        
        if not good_answers:
            # Even low-scoring answers might have some value
            good_answers = [answer for answer, score in ranked_answers[:2]]
        
        if not good_answers:
            return self.config.RESPONSE_TEMPLATES["no_data"]
        
        # Use the best answer(s)
        if len(good_answers) == 1:
            response = f"**{self.config.RESPONSE_TEMPLATES['qa_found']}**\n\n{good_answers[0]}"
        else:
            response = f"**{self.config.RESPONSE_TEMPLATES['multiple_matches']}**\n\n"
            for i, answer in enumerate(good_answers[:3], 1):
                response += f"{i}. {answer}\n"
            
            if len(good_answers) > 3:
                response += f"\n... and {len(good_answers) - 3} more relevant answers."
        
        return response
    
    def fine_tune_model(self, training_data_path: str) -> bool:
        """Fine-tune the model on new data"""
        if self.fine_tuned_model is None:
            self.fine_tuned_model = FineTunedModel()
        
        success = self.fine_tuned_model.fine_tune(
            training_data_path,
            self.config.FINE_TUNED_MODEL_PATH,
            self.config.FINE_TUNE_EPOCHS
        )
        
        if success:
            # Reload the fine-tuned model
            self.fine_tuned_model.load_model()
        
        return success
    
    def clear_history(self):
        """Clear conversation history"""
        self.conversation_history = []
        self.logger.info("Conversation history cleared")