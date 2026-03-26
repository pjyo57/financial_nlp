"""
Sentiment Analysis Service
Analyzes customer feedback and text for sentiment insights
"""
import re
import json
from datetime import datetime
from typing import Dict, List, Any, Optional, Tuple
from dataclasses import dataclass
from enum import Enum
import numpy as np
from transformers import pipeline, AutoTokenizer, AutoModelForSequenceClassification
from config.settings import settings
import logging

logger = logging.getLogger(__name__)

class SentimentLabel(Enum):
    POSITIVE = "positive"
    NEGATIVE = "negative"
    NEUTRAL = "neutral"

@dataclass
class SentimentResult:
    label: SentimentLabel
    score: float
    confidence: float
    emotions: Dict[str, float]
    keywords: List[str]
    aspects: Dict[str, str]

class SentimentAnalyzer:
    """Advanced sentiment analysis with emotion detection and aspect-based analysis"""
    
    def __init__(self):
        self.sentiment_pipeline = None
        self.emotion_pipeline = None
        self.aspect_keywords = self._load_aspect_keywords()
        self._initialize_models()
    
    def _initialize_models(self):
        """Initialize sentiment analysis models"""
        try:
            # Initialize sentiment analysis pipeline
            self.sentiment_pipeline = pipeline(
                "sentiment-analysis",
                model="cardiffnlp/twitter-roberta-base-sentiment-latest",
                tokenizer="cardiffnlp/twitter-roberta-base-sentiment-latest"
            )
            
            # Initialize emotion detection pipeline
            self.emotion_pipeline = pipeline(
                "text-classification",
                model="j-hartmann/emotion-english-distilroberta-base",
                tokenizer="j-hartmann/emotion-english-distilroberta-base"
            )
            
            logger.info("Sentiment analysis models initialized successfully")
            
        except Exception as e:
            logger.error(f"Error initializing sentiment models: {e}")
            # Fallback to mock analysis
            self.sentiment_pipeline = None
            self.emotion_pipeline = None
    
    def _load_aspect_keywords(self) -> Dict[str, List[str]]:
        """Load keywords for aspect-based sentiment analysis"""
        
        return {
            "service_quality": [
                "service", "support", "help", "assistance", "staff", "team",
                "representative", "agent", "customer service", "response time"
            ],
            "product_features": [
                "feature", "functionality", "interface", "design", "usability",
                "performance", "speed", "reliability", "quality"
            ],
            "pricing": [
                "price", "cost", "fee", "charge", "expensive", "cheap",
                "affordable", "value", "money", "payment"
            ],
            "user_experience": [
                "experience", "easy", "difficult", "intuitive", "confusing",
                "convenient", "accessible", "navigation", "user-friendly"
            ],
            "security": [
                "security", "safe", "secure", "privacy", "protection",
                "fraud", "trust", "reliable", "authentication"
            ],
            "mobile_app": [
                "app", "mobile", "phone", "android", "ios", "smartphone",
                "tablet", "download", "install"
            ],
            "website": [
                "website", "site", "online", "web", "browser", "login",
                "account", "portal", "platform"
            ]
        }
    
    async def analyze_text(self, text: str) -> Dict[str, Any]:
        """Analyze sentiment of a single text"""
        
        if not text or not text.strip():
            return self._empty_result()
        
        try:
            # Clean and preprocess text
            cleaned_text = self._preprocess_text(text)
            
            # Perform sentiment analysis
            sentiment_result = await self._analyze_sentiment(cleaned_text)
            
            # Detect emotions
            emotions = await self._detect_emotions(cleaned_text)
            
            # Extract keywords
            keywords = self._extract_keywords(cleaned_text)
            
            # Aspect-based sentiment analysis
            aspects = await self._analyze_aspects(cleaned_text)
            
            return {
                "text": text,
                "sentiment": sentiment_result["label"],
                "score": sentiment_result["score"],
                "confidence": sentiment_result["confidence"],
                "emotions": emotions,
                "keywords": keywords,
                "aspects": aspects,
                "timestamp": datetime.now().isoformat(),
                "processed_text": cleaned_text
            }
            
        except Exception as e:
            logger.error(f"Error analyzing text sentiment: {e}")
            return self._error_result(str(e))
    
    async def analyze_batch(self, texts: List[str]) -> List[Dict[str, Any]]:
        """Analyze sentiment for multiple texts"""
        
        results = []
        for text in texts:
            result = await self.analyze_text(text)
            results.append(result)
        
        return results
    
    async def analyze_feedback(
        self,
        feedback_data: List[Dict[str, Any]],
        group_by: str = "category"
    ) -> Dict[str, Any]:
        """Analyze customer feedback with grouping and aggregation"""
        
        results = {
            "total_feedback": len(feedback_data),
            "overall_sentiment": {"positive": 0, "negative": 0, "neutral": 0},
            "sentiment_distribution": {},
            "emotion_analysis": {},
            "aspect_analysis": {},
            "keywords": {},
            "groups": {}
        }
        
        group_results = {}
        
        for feedback in feedback_data:
            text = feedback.get("text", "")
            group_key = feedback.get(group_by, "unknown")
            
            # Initialize group if not exists
            if group_key not in group_results:
                group_results[group_key] = {
                    "texts": [],
                    "sentiments": [],
                    "emotions": [],
                    "aspects": {}
                }
            
            # Analyze individual feedback
            analysis = await self.analyze_text(text)
            
            # Update overall stats
            sentiment_label = analysis["sentiment"]
            results["overall_sentiment"][sentiment_label] += 1
            
            # Update group stats
            group_results[group_key]["texts"].append(text)
            group_results[group_key]["sentiments"].append(analysis)
            
            # Aggregate emotions
            for emotion, score in analysis["emotions"].items():
                if emotion not in results["emotion_analysis"]:
                    results["emotion_analysis"][emotion] = []
                results["emotion_analysis"][emotion].append(score)
            
            # Aggregate aspects
            for aspect, sentiment in analysis["aspects"].items():
                if aspect not in results["aspect_analysis"]:
                    results["aspect_analysis"][aspect] = {"positive": 0, "negative": 0, "neutral": 0}
                results["aspect_analysis"][aspect][sentiment] += 1
        
        # Calculate aggregated metrics
        results["sentiment_distribution"] = {
            "positive": results["overall_sentiment"]["positive"] / len(feedback_data),
            "negative": results["overall_sentiment"]["negative"] / len(feedback_data),
            "neutral": results["overall_sentiment"]["neutral"] / len(feedback_data)
        }
        
        # Calculate average emotions
        for emotion, scores in results["emotion_analysis"].items():
            results["emotion_analysis"][emotion] = {
                "average": np.mean(scores),
                "max": np.max(scores),
                "min": np.min(scores)
            }
        
        # Process group results
        for group_key, group_data in group_results.items():
            sentiments = [s["sentiment"] for s in group_data["sentiments"]]
            sentiment_counts = {"positive": 0, "negative": 0, "neutral": 0}
            
            for sentiment in sentiments:
                sentiment_counts[sentiment] += 1
            
            results["groups"][group_key] = {
                "count": len(group_data["texts"]),
                "sentiment_distribution": {
                    k: v / len(sentiments) for k, v in sentiment_counts.items()
                },
                "average_score": np.mean([s["score"] for s in group_data["sentiments"]]),
                "top_keywords": self._get_top_keywords(group_data["texts"])
            }
        
        return results
    
    async def _analyze_sentiment(self, text: str) -> Dict[str, Any]:
        """Perform sentiment analysis on text"""
        
        if self.sentiment_pipeline:
            try:
                result = self.sentiment_pipeline(text)[0]
                
                # Map labels to standard format
                label_mapping = {
                    "LABEL_0": "negative",
                    "LABEL_1": "neutral", 
                    "LABEL_2": "positive",
                    "NEGATIVE": "negative",
                    "NEUTRAL": "neutral",
                    "POSITIVE": "positive"
                }
                
                mapped_label = label_mapping.get(result["label"], result["label"].lower())
                
                return {
                    "label": mapped_label,
                    "score": result["score"],
                    "confidence": result["score"]
                }
                
            except Exception as e:
                logger.error(f"Error in sentiment analysis: {e}")
                return self._fallback_sentiment(text)
        
        return self._fallback_sentiment(text)
    
    async def _detect_emotions(self, text: str) -> Dict[str, float]:
        """Detect emotions in text"""
        
        if self.emotion_pipeline:
            try:
                results = self.emotion_pipeline(text)
                emotions = {}
                
                for result in results:
                    emotions[result["label"]] = result["score"]
                
                return emotions
                
            except Exception as e:
                logger.error(f"Error in emotion detection: {e}")
                return self._fallback_emotions()
        
        return self._fallback_emotions()
    
    def _extract_keywords(self, text: str) -> List[str]:
        """Extract keywords from text"""
        
        # Simple keyword extraction (in production, use more sophisticated NLP)
        words = re.findall(r'\b\w+\b', text.lower())
        
        # Filter out common stop words
        stop_words = {
            'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for',
            'of', 'with', 'by', 'is', 'are', 'was', 'were', 'be', 'been', 'have',
            'has', 'had', 'will', 'would', 'could', 'should', 'may', 'might', 'can',
            'i', 'you', 'he', 'she', 'it', 'we', 'they', 'me', 'him', 'her', 'us', 'them'
        }
        
        keywords = [word for word in words if word not in stop_words and len(word) > 3]
        
        # Return top keywords by frequency
        from collections import Counter
        word_freq = Counter(keywords)
        return [word for word, freq in word_freq.most_common(10)]
    
    async def _analyze_aspects(self, text: str) -> Dict[str, str]:
        """Perform aspect-based sentiment analysis"""
        
        aspects = {}
        text_lower = text.lower()
        
        for aspect, keywords in self.aspect_keywords.items():
            for keyword in keywords:
                if keyword in text_lower:
                    # Extract sentence containing the keyword
                    sentences = re.split(r'[.!?]+', text)
                    for sentence in sentences:
                        if keyword in sentence.lower():
                            # Analyze sentiment of this sentence
                            sentence_sentiment = await self._analyze_sentiment(sentence)
                            aspects[aspect] = sentence_sentiment["label"]
                            break
                    break
        
        return aspects
    
    def _preprocess_text(self, text: str) -> str:
        """Clean and preprocess text"""
        
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text).strip()
        
        # Handle common contractions
        contractions = {
            "n't": " not",
            "'re": " are",
            "'ve": " have",
            "'ll": " will",
            "'d": " would",
            "'m": " am"
        }
        
        for contraction, expansion in contractions.items():
            text = text.replace(contraction, expansion)
        
        return text
    
    def _fallback_sentiment(self, text: str) -> Dict[str, Any]:
        """Fallback sentiment analysis using simple rules"""
        
        positive_words = {
            'good', 'great', 'excellent', 'amazing', 'wonderful', 'fantastic',
            'love', 'like', 'enjoy', 'happy', 'satisfied', 'pleased', 'awesome',
            'perfect', 'outstanding', 'brilliant', 'superb', 'marvelous'
        }
        
        negative_words = {
            'bad', 'terrible', 'awful', 'horrible', 'hate', 'dislike', 'angry',
            'disappointed', 'frustrated', 'annoyed', 'upset', 'sad', 'poor',
            'worst', 'disgusting', 'pathetic', 'useless', 'broken'
        }
        
        words = set(re.findall(r'\b\w+\b', text.lower()))
        
        positive_count = len(words.intersection(positive_words))
        negative_count = len(words.intersection(negative_words))
        
        if positive_count > negative_count:
            return {"label": "positive", "score": 0.7, "confidence": 0.6}
        elif negative_count > positive_count:
            return {"label": "negative", "score": 0.7, "confidence": 0.6}
        else:
            return {"label": "neutral", "score": 0.5, "confidence": 0.5}
    
    def _fallback_emotions(self) -> Dict[str, float]:
        """Fallback emotion detection"""
        return {
            "joy": 0.3,
            "sadness": 0.2,
            "anger": 0.1,
            "fear": 0.1,
            "surprise": 0.2,
            "disgust": 0.1
        }
    
    def _get_top_keywords(self, texts: List[str]) -> List[str]:
        """Get top keywords from multiple texts"""
        
        all_keywords = []
        for text in texts:
            keywords = self._extract_keywords(text)
            all_keywords.extend(keywords)
        
        from collections import Counter
        word_freq = Counter(all_keywords)
        return [word for word, freq in word_freq.most_common(5)]
    
    def _empty_result(self) -> Dict[str, Any]:
        """Return empty result for invalid input"""
        return {
            "text": "",
            "sentiment": "neutral",
            "score": 0.0,
            "confidence": 0.0,
            "emotions": {},
            "keywords": [],
            "aspects": {},
            "timestamp": datetime.now().isoformat(),
            "error": "Empty or invalid text"
        }
    
    def _error_result(self, error_message: str) -> Dict[str, Any]:
        """Return error result"""
        return {
            "text": "",
            "sentiment": "neutral",
            "score": 0.0,
            "confidence": 0.0,
            "emotions": {},
            "keywords": [],
            "aspects": {},
            "timestamp": datetime.now().isoformat(),
            "error": error_message
        }
    
    def get_model_info(self) -> Dict[str, Any]:
        """Get information about loaded models"""
        return {
            "sentiment_model": "cardiffnlp/twitter-roberta-base-sentiment-latest" if self.sentiment_pipeline else "fallback",
            "emotion_model": "j-hartmann/emotion-english-distilroberta-base" if self.emotion_pipeline else "fallback",
            "aspect_categories": list(self.aspect_keywords.keys()),
            "supports_batch": True,
            "supports_emotions": self.emotion_pipeline is not None
        }
