from fastapi import APIRouter, HTTPException, Depends
from pydantic import BaseModel, Field
from typing import List, Dict, Any, Optional
from datetime import datetime, timedelta
import logging
from services.data_processor import DataProcessor
from config.database import get_db
from sqlalchemy.orm import Session

router = APIRouter(
    prefix="/analytics",
    tags=["analytics"]
)

logger = logging.getLogger(__name__)

class TimeSeriesData(BaseModel):
    timestamp: datetime
    value: float
    category: Optional[str] = None

class ForecastRequest(BaseModel):
    data: List[TimeSeriesData]
    forecast_horizon: int = Field(default=30, description="Number of periods to forecast")
    model_type: str = Field(default="arima", description="Model type: arima, lstm, prophet")
    confidence_interval: float = Field(default=0.95, description="Confidence interval for predictions")

class ForecastResponse(BaseModel):
    forecast_data: List[Dict[str, Any]]
    model_accuracy: Dict[str, float]
    confidence_intervals: List[Dict[str, Any]]
    trend_analysis: Dict[str, Any]
    seasonal_patterns: Dict[str, Any]

class CustomerBehaviorRequest(BaseModel):
    customer_data: List[Dict[str, Any]]
    analysis_type: str = Field(default="segmentation", description="Analysis type: segmentation, churn, lifetime_value")
    features: List[str] = Field(default=["purchase_frequency", "avg_order_value", "recency"])

class CustomerBehaviorResponse(BaseModel):
    segments: List[Dict[str, Any]]
    insights: List[str]
    recommendations: List[str]
    model_performance: Dict[str, float]

class MarketAnalysisRequest(BaseModel):
    market_data: List[Dict[str, Any]]
    analysis_period: int = Field(default=90, description="Analysis period in days")
    metrics: List[str] = Field(default=["growth_rate", "market_share", "volatility"])

class MarketAnalysisResponse(BaseModel):
    market_trends: Dict[str, Any]
    competitive_analysis: Dict[str, Any]
    risk_assessment: Dict[str, Any]
    opportunities: List[str]

@router.post("/forecast", response_model=ForecastResponse)
async def generate_forecast(
    request: ForecastRequest,
    db: Session = Depends(get_db)
):
    """
    Generate predictive forecasts for business metrics
    """
    try:
        data_processor = DataProcessor()
        
        # Convert data to required format
        time_series = []
        for item in request.data:
            time_series.append({
                'timestamp': item.timestamp,
                'value': item.value,
                'category': item.category
            })
        
        # Generate forecast
        forecast_result = data_processor.generate_forecast(
            data=time_series,
            horizon=request.forecast_horizon,
            model_type=request.model_type,
            confidence_interval=request.confidence_interval
        )
        
        return ForecastResponse(
            forecast_data=forecast_result['forecast'],
            model_accuracy=forecast_result['accuracy'],
            confidence_intervals=forecast_result['confidence_intervals'],
            trend_analysis=forecast_result['trend_analysis'],
            seasonal_patterns=forecast_result['seasonal_patterns']
        )
        
    except Exception as e:
        logger.error(f"Forecast generation error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Forecast generation failed: {str(e)}")

@router.post("/customer-behavior", response_model=CustomerBehaviorResponse)
async def analyze_customer_behavior(
    request: CustomerBehaviorRequest,
    db: Session = Depends(get_db)
):
    """
    Analyze customer behavior patterns and segments
    """
    try:
        data_processor = DataProcessor()
        
        # Perform customer behavior analysis
        analysis_result = data_processor.analyze_customer_behavior(
            customer_data=request.customer_data,
            analysis_type=request.analysis_type,
            features=request.features
        )
        
        return CustomerBehaviorResponse(
            segments=analysis_result['segments'],
            insights=analysis_result['insights'],
            recommendations=analysis_result['recommendations'],
            model_performance=analysis_result['model_performance']
        )
        
    except Exception as e:
        logger.error(f"Customer behavior analysis error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Customer behavior analysis failed: {str(e)}")

@router.post("/market-analysis", response_model=MarketAnalysisResponse)
async def analyze_market_trends(
    request: MarketAnalysisRequest,
    db: Session = Depends(get_db)
):
    """
    Analyze market trends and competitive landscape
    """
    try:
        data_processor = DataProcessor()
        
        # Perform market analysis
        analysis_result = data_processor.analyze_market_trends(
            market_data=request.market_data,
            analysis_period=request.analysis_period,
            metrics=request.metrics
        )
        
        return MarketAnalysisResponse(
            market_trends=analysis_result['trends'],
            competitive_analysis=analysis_result['competitive_analysis'],
            risk_assessment=analysis_result['risk_assessment'],
            opportunities=analysis_result['opportunities']
        )
        
    except Exception as e:
        logger.error(f"Market analysis error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Market analysis failed: {str(e)}")

@router.get("/dashboard-metrics")
async def get_dashboard_metrics(
    date_range: Optional[str] = "30d",
    db: Session = Depends(get_db)
):
    """
    Get key metrics for analytics dashboard
    """
    try:
        data_processor = DataProcessor()
        
        metrics = data_processor.get_dashboard_metrics(date_range=date_range)
        
        return {
            "kpi_metrics": metrics['kpi'],
            "performance_metrics": metrics['performance'],
            "trend_indicators": metrics['trends'],
            "alerts": metrics['alerts'],
            "timestamp": datetime.now().isoformat()
        }
        
    except Exception as e:
        logger.error(f"Dashboard metrics error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Failed to get dashboard metrics: {str(e)}")

@router.get("/performance-report")
async def generate_performance_report(
    start_date: datetime,
    end_date: datetime,
    report_type: str = "comprehensive",
    db: Session = Depends(get_db)
):
    """
    Generate comprehensive performance report
    """
    try:
        data_processor = DataProcessor()
        
        report = data_processor.generate_performance_report(
            start_date=start_date,
            end_date=end_date,
            report_type=report_type
        )
        
        return report
        
    except Exception as e:
        logger.error(f"Performance report error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Performance report generation failed: {str(e)}")

@router.get("/anomaly-detection")
async def detect_anomalies(
    metric: str,
    time_window: int = 7,
    sensitivity: float = 0.8,
    db: Session = Depends(get_db)
):
    """
    Detect anomalies in business metrics
    """
    try:
        data_processor = DataProcessor()
        
        anomalies = data_processor.detect_anomalies(
            metric=metric,
            time_window=time_window,
            sensitivity=sensitivity
        )
        
        return {
            "anomalies": anomalies,
            "analysis_period": f"{time_window} days",
            "sensitivity_level": sensitivity,
            "timestamp": datetime.now().isoformat()
        }
        
    except Exception as e:
        logger.error(f"Anomaly detection error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Anomaly detection failed: {str(e)}")

@router.get("/predictive-insights")
async def get_predictive_insights(
    business_area: str = "sales",
    time_horizon: int = 30,
    db: Session = Depends(get_db)
):
    """
    Get predictive insights for business planning
    """
    try:
        data_processor = DataProcessor()
        
        insights = data_processor.get_predictive_insights(
            business_area=business_area,
            time_horizon=time_horizon
        )
        
        return {
            "insights": insights,
            "business_area": business_area,
            "forecast_horizon": f"{time_horizon} days",
            "generated_at": datetime.now().isoformat()
        }
        
    except Exception as e:
        logger.error(f"Predictive insights error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Failed to get predictive insights: {str(e)}")

@router.post("/custom-analysis")
async def perform_custom_analysis(
    data: List[Dict[str, Any]],
    analysis_config: Dict[str, Any],
    db: Session = Depends(get_db)
):
    """
    Perform custom data analysis based on configuration
    """
    try:
        data_processor = DataProcessor()
        
        results = data_processor.perform_custom_analysis(
            data=data,
            config=analysis_config
        )
        
        return {
            "results": results,
            "analysis_type": analysis_config.get("type", "custom"),
            "timestamp": datetime.now().isoformat()
        }
        
    except Exception as e:
        logger.error(f"Custom analysis error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Custom analysis failed: {str(e)}")
