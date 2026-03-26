from fastapi import APIRouter, HTTPException, Depends
from pydantic import BaseModel, Field
from typing import List, Dict, Any, Optional
from datetime import datetime
import logging
from services.fraud_detection import FraudDetectionService
from config.database import get_db
from sqlalchemy.orm import Session

router = APIRouter(
    prefix="/fraud",
    tags=["fraud_detection"]
)

logger = logging.getLogger(__name__)

class TransactionData(BaseModel):
    transaction_id: str
    amount: float
    timestamp: datetime
    user_id: str
    merchant_id: str
    category: str
    location: Optional[str] = None
    payment_method: str
    description: Optional[str] = None

class FraudDetectionRequest(BaseModel):
    transactions: List[TransactionData]
    model_type: str = Field(default="isolation_forest", description="Model type: isolation_forest, one_class_svm, autoencoder")
    threshold: float = Field(default=0.5, description="Anomaly threshold")

class FraudDetectionResponse(BaseModel):
    transaction_id: str
    is_fraud: bool
    fraud_score: float
    risk_level: str
    reasons: List[str]
    recommendations: List[str]

class BatchFraudDetectionResponse(BaseModel):
    total_transactions: int
    flagged_transactions: int
    fraud_rate: float
    results: List[FraudDetectionResponse]
    model_performance: Dict[str, Any]

@router.post("/detect", response_model=BatchFraudDetectionResponse)
async def detect_fraud(
    request: FraudDetectionRequest,
    db: Session = Depends(get_db)
):
    """
    Detect fraudulent transactions using ML models
    """
    try:
        fraud_service = FraudDetectionService()
        
        # Convert transactions to required format
        transaction_data = []
        for tx in request.transactions:
            transaction_data.append({
                'transaction_id': tx.transaction_id,
                'amount': tx.amount,
                'timestamp': tx.timestamp,
                'user_id': tx.user_id,
                'merchant_id': tx.merchant_id,
                'category': tx.category,
                'location': tx.location or '',
                'payment_method': tx.payment_method,
                'description': tx.description or ''
            })
        
        # Perform fraud detection
        results = fraud_service.detect_fraud(
            transactions=transaction_data,
            model_type=request.model_type,
            threshold=request.threshold
        )
        
        # Format response
        fraud_results = []
        flagged_count = 0
        
        for result in results:
            is_fraud = result['fraud_score'] > request.threshold
            if is_fraud:
                flagged_count += 1
                
            fraud_results.append(FraudDetectionResponse(
                transaction_id=result['transaction_id'],
                is_fraud=is_fraud,
                fraud_score=result['fraud_score'],
                risk_level=result['risk_level'],
                reasons=result['reasons'],
                recommendations=result['recommendations']
            ))
        
        return BatchFraudDetectionResponse(
            total_transactions=len(request.transactions),
            flagged_transactions=flagged_count,
            fraud_rate=flagged_count / len(request.transactions) if request.transactions else 0,
            results=fraud_results,
            model_performance=results[0].get('model_performance', {}) if results else {}
        )
        
    except Exception as e:
        logger.error(f"Fraud detection error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Fraud detection failed: {str(e)}")

@router.get("/models", response_model=List[Dict[str, Any]])
async def get_available_models():
    """
    Get list of available fraud detection models
    """
    try:
        fraud_service = FraudDetectionService()
        models = fraud_service.get_available_models()
        return models
        
    except Exception as e:
        logger.error(f"Error getting models: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Failed to get models: {str(e)}")

@router.post("/train")
async def train_model(
    model_type: str,
    training_data: List[Dict[str, Any]],
    db: Session = Depends(get_db)
):
    """
    Train a new fraud detection model
    """
    try:
        fraud_service = FraudDetectionService()
        
        # Train model
        model_info = fraud_service.train_model(
            model_type=model_type,
            training_data=training_data
        )
        
        return {
            "message": "Model trained successfully",
            "model_info": model_info,
            "timestamp": datetime.now().isoformat()
        }
        
    except Exception as e:
        logger.error(f"Model training error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Model training failed: {str(e)}")

@router.get("/statistics")
async def get_fraud_statistics(
    start_date: Optional[datetime] = None,
    end_date: Optional[datetime] = None,
    db: Session = Depends(get_db)
):
    """
    Get fraud detection statistics
    """
    try:
        fraud_service = FraudDetectionService()
        
        stats = fraud_service.get_fraud_statistics(
            start_date=start_date,
            end_date=end_date
        )
        
        return stats
        
    except Exception as e:
        logger.error(f"Error getting statistics: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Failed to get statistics: {str(e)}")

@router.post("/feedback")
async def submit_feedback(
    transaction_id: str,
    is_fraud: bool,
    feedback_notes: Optional[str] = None,
    db: Session = Depends(get_db)
):
    """
    Submit feedback for improving fraud detection models
    """
    try:
        fraud_service = FraudDetectionService()
        
        result = fraud_service.submit_feedback(
            transaction_id=transaction_id,
            is_fraud=is_fraud,
            notes=feedback_notes
        )
        
        return {
            "message": "Feedback submitted successfully",
            "transaction_id": transaction_id,
            "timestamp": datetime.now().isoformat()
        }
        
    except Exception as e:
        logger.error(f"Feedback submission error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Failed to submit feedback: {str(e)}")

@router.get("/alerts")
async def get_fraud_alerts(
    severity: Optional[str] = None,
    limit: int = 100,
    db: Session = Depends(get_db)
):
    """
    Get recent fraud alerts
    """
    try:
        fraud_service = FraudDetectionService()
        
        alerts = fraud_service.get_fraud_alerts(
            severity=severity,
            limit=limit
        )
        
        return alerts
        
    except Exception as e:
        logger.error(f"Error getting alerts: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Failed to get alerts: {str(e)}")
