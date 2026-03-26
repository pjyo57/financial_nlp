"""
Sentiment Analysis API Router
"""
from fastapi import APIRouter, Depends, HTTPException, BackgroundTasks
from pydantic import BaseModel
from typing import List, Dict, Any, Optional
from datetime import datetime
from api.routers.auth import verify_token, TokenData
from services.sentiment_analyzer import SentimentAnalyzer

router = APIRouter()

# Initialize sentiment analyzer
sentiment_analyzer = SentimentAnalyzer()

# Pydantic models
class TextAnalysisRequest(BaseModel):
    text: str
    include_emotions: bool = True
    include_aspects: bool = True

class BatchAnalysisRequest(BaseModel):
    texts: List[str]
    include_emotions: bool = True
    include_aspects: bool = True

class FeedbackAnalysisRequest(BaseModel):
    feedback_data: List[Dict[str, Any]]
    group_by: str = "category"

class SentimentResult(BaseModel):
    text: str
    sentiment: str
    score: float
    confidence: float
    emotions: Dict[str, float]
    aspects: Dict[str, str]
    keywords: List[str]
    timestamp: datetime

# Routes
@router.post("/analyze", response_model=SentimentResult)
async def analyze_sentiment(
    request: TextAnalysisRequest,
    token_data: TokenData = Depends(verify_token)
):
    """Analyze sentiment of a single text"""
    
    try:
        result = await sentiment_analyzer.analyze_text(request.text)
        
        return SentimentResult(
            text=result["text"],
            sentiment=result["sentiment"],
            score=result["score"],
            confidence=result["confidence"],
            emotions=result["emotions"] if request.include_emotions else {},
            aspects=result["aspects"] if request.include_aspects else {},
            keywords=result["keywords"],
            timestamp=datetime.fromisoformat(result["timestamp"])
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error analyzing sentiment: {str(e)}")

@router.post("/analyze-batch")
async def analyze_batch_sentiment(
    request: BatchAnalysisRequest,
    token_data: TokenData = Depends(verify_token)
):
    """Analyze sentiment for multiple texts"""
    
    try:
        results = await sentiment_analyzer.analyze_batch(request.texts)
        
        formatted_results = []
        for result in results:
            formatted_results.append(SentimentResult(
                text=result["text"],
                sentiment=result["sentiment"],
                score=result["score"],
                confidence=result["confidence"],
                emotions=result["emotions"] if request.include_emotions else {},
                aspects=result["aspects"] if request.include_aspects else {},
                keywords=result["keywords"],
                timestamp=datetime.fromisoformat(result["timestamp"])
            ))
        
        return {
            "total_texts": len(request.texts),
            "results": formatted_results
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error analyzing batch sentiment: {str(e)}")

@router.post("/analyze-feedback")
async def analyze_customer_feedback(
    request: FeedbackAnalysisRequest,
    token_data: TokenData = Depends(verify_token)
):
    """Analyze customer feedback with aggregation"""
    
    try:
        result = await sentiment_analyzer.analyze_feedback(
            request.feedback_data,
            request.group_by
        )
        
        return result
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error analyzing feedback: {str(e)}")

@router.get("/trends")
async def get_sentiment_trends(
    days: int = 30,
    token_data: TokenData = Depends(verify_token)
):
    """Get sentiment trends over time"""
    
    try:
        # Mock trend data - in real implementation, fetch from database
        import numpy as np
        from datetime import timedelta
        
        dates = []
        sentiment_scores = []
        
        for i in range(days):
            date = datetime.now() - timedelta(days=days-i-1)
            dates.append(date.strftime('%Y-%m-%d'))
            sentiment_scores.append(np.random.normal(0.6, 0.2))
        
        # Clip scores to valid range
        sentiment_scores = [max(0, min(1, score)) for score in sentiment_scores]
        
        return {
            "period": f"{days} days",
            "dates": dates,
            "sentiment_scores": sentiment_scores,
            "average_sentiment": np.mean(sentiment_scores),
            "trend": "increasing" if sentiment_scores[-1] > sentiment_scores[0] else "decreasing"
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error retrieving sentiment trends: {str(e)}")

@router.get("/distribution")
async def get_sentiment_distribution(
    token_data: TokenData = Depends(verify_token)
):
    """Get sentiment distribution statistics"""
    
    try:
        # Mock distribution data
        distribution = {
            "positive": 0.65,
            "neutral": 0.25,
            "negative": 0.10,
            "total_analyzed": 5420,
            "period": "last 30 days"
        }
        
        return distribution
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error retrieving sentiment distribution: {str(e)}")

@router.get("/emotions")
async def get_emotion_analysis(
    token_data: TokenData = Depends(verify_token)
):
    """Get emotion analysis overview"""
    
    try:
        # Mock emotion data
        emotions = {
            "joy": 0.45,
            "trust": 0.38,
            "anticipation": 0.32,
            "surprise": 0.25,
            "fear": 0.18,
            "sadness": 0.15,
            "anger": 0.12,
            "disgust": 0.08
        }
        
        return {
            "emotions": emotions,
            "dominant_emotion": max(emotions, key=emotions.get),
            "emotional_intensity": sum(emotions.values()) / len(emotions),
            "period": "last 30 days"
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error retrieving emotion analysis: {str(e)}")

@router.get("/aspects")
async def get_aspect_analysis(
    token_data: TokenData = Depends(verify_token)
):
    """Get aspect-based sentiment analysis"""
    
    try:
        # Mock aspect data
        aspects = {
            "service_quality": {"positive": 78, "neutral": 15, "negative": 7},
            "product_features": {"positive": 65, "neutral": 25, "negative": 10},
            "pricing": {"positive": 45, "neutral": 35, "negative": 20},
            "user_experience": {"positive": 82, "neutral": 12, "negative": 6},
            "security": {"positive": 88, "neutral": 10, "negative": 2},
            "mobile_app": {"positive": 70, "neutral": 20, "negative": 10},
            "website": {"positive": 75, "neutral": 18, "negative": 7}
        }
        
        return {
            "aspects": aspects,
            "best_aspect": max(aspects, key=lambda x: aspects[x]["positive"]),
            "worst_aspect": max(aspects, key=lambda x: aspects[x]["negative"]),
            "period": "last 30 days"
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error retrieving aspect analysis: {str(e)}")

@router.get("/keywords")
async def get_sentiment_keywords(
    sentiment_type: str = "positive",
    limit: int = 20,
    token_data: TokenData = Depends(verify_token)
):
    """Get top keywords by sentiment type"""
    
    try:
        # Mock keyword data
        keywords = {
            "positive": [
                "excellent", "great", "amazing", "wonderful", "fantastic",
                "love", "perfect", "outstanding", "brilliant", "superb",
                "satisfied", "impressed", "recommend", "quality", "professional"
            ],
            "negative": [
                "terrible", "awful", "disappointed", "frustrated", "horrible",
                "waste", "useless", "worst", "broken", "failed",
                "angry", "disgusted", "pathetic", "ridiculous", "unacceptable"
            ],
            "neutral": [
                "okay", "average", "normal", "standard", "typical",
                "regular", "common", "usual", "moderate", "acceptable"
            ]
        }
        
        if sentiment_type not in keywords:
            raise HTTPException(status_code=400, detail="Invalid sentiment type")
        
        return {
            "sentiment_type": sentiment_type,
            "keywords": keywords[sentiment_type][:limit],
            "total_keywords": len(keywords[sentiment_type])
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error retrieving keywords: {str(e)}")

@router.get("/model-info")
async def get_model_info(
    token_data: TokenData = Depends(verify_token)
):
    """Get information about the sentiment analysis model"""
    
    try:
        model_info = sentiment_analyzer.get_model_info()
        return model_info
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error retrieving model info: {str(e)}")

@router.post("/compare")
async def compare_sentiments(
    texts: List[str],
    token_data: TokenData = Depends(verify_token)
):
    """Compare sentiments of multiple texts"""
    
    try:
        if len(texts) < 2:
            raise HTTPException(status_code=400, detail="At least 2 texts required for comparison")
        
        results = await sentiment_analyzer.analyze_batch(texts)
        
        comparison = {
            "texts": texts,
            "results": results,
            "most_positive": max(results, key=lambda x: x["score"] if x["sentiment"] == "positive" else 0),
            "most_negative": min(results, key=lambda x: x["score"] if x["sentiment"] == "negative" else 1),
            "average_sentiment": sum(r["score"] for r in results) / len(results),
            "sentiment_variance": np.var([r["score"] for r in results])
        }
        
        return comparison
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error comparing sentiments: {str(e)}")

@router.post("/export")
async def export_sentiment_data(
    export_format: str = "csv",
    date_range: Optional[Dict[str, str]] = None,
    token_data: TokenData = Depends(verify_token)
):
    """Export sentiment analysis data"""
    
    try:
        # Mock export functionality
        if export_format not in ["csv", "json", "xlsx"]:
            raise HTTPException(status_code=400, detail="Invalid export format")
        
        # In real implementation, generate and return file
        return {
            "message": f"Sentiment data export initiated",
            "format": export_format,
            "date_range": date_range,
            "download_url": f"/api/v1/sentiment/downloads/sentiment_data_{datetime.now().strftime('%Y%m%d')}.{export_format}"
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error exporting data: {str(e)}")
