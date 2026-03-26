"""
Report generation router
"""
from fastapi import APIRouter, Depends, HTTPException, BackgroundTasks
from pydantic import BaseModel
from datetime import datetime, date
from typing import Optional, List, Dict, Any
from api.routers.auth import verify_token, TokenData
from services.report_generator import ReportGenerator
from services.data_processor import DataProcessor
import json

router = APIRouter()

# Pydantic models
class ReportRequest(BaseModel):
    report_type: str  # monthly, quarterly, annual, custom
    start_date: Optional[date] = None
    end_date: Optional[date] = None
    categories: Optional[List[str]] = None
    include_charts: bool = True
    format: str = "json"  # json, pdf, html

class ReportResponse(BaseModel):
    id: int
    title: str
    report_type: str
    summary: str
    metrics: Dict[str, Any]
    generated_at: datetime
    status: str
    download_url: Optional[str] = None

class ReportMetrics(BaseModel):
    total_revenue: float
    total_expenses: float
    profit_margin: float
    transaction_count: int
    average_transaction_value: float
    top_categories: List[Dict[str, Any]]

# Routes
@router.post("/generate", response_model=ReportResponse)
async def generate_report(
    request: ReportRequest,
    background_tasks: BackgroundTasks,
    token_data: TokenData = Depends(verify_token)
):
    """Generate a comprehensive business report"""
    
    # Initialize report generator
    report_generator = ReportGenerator()
    
    # Generate report in background
    background_tasks.add_task(
        report_generator.generate_report,
        user_email=token_data.email,
        report_type=request.report_type,
        start_date=request.start_date,
        end_date=request.end_date,
        categories=request.categories,
        include_charts=request.include_charts,
        format=request.format
    )
    
    # Return immediate response
    return ReportResponse(
        id=12345,
        title=f"{request.report_type.capitalize()} Business Report",
        report_type=request.report_type,
        summary="Report generation initiated. You will be notified when ready.",
        metrics={
            "status": "processing",
            "estimated_completion": "2-3 minutes"
        },
        generated_at=datetime.now(),
        status="processing"
    )

@router.get("/", response_model=List[ReportResponse])
async def get_reports(
    limit: int = 10,
    skip: int = 0,
    token_data: TokenData = Depends(verify_token)
):
    """Get user's generated reports"""
    
    # Mock data - in real implementation, fetch from database
    reports = [
        ReportResponse(
            id=1,
            title="Monthly Business Report - December 2024",
            report_type="monthly",
            summary="Strong performance with 15% growth in revenue and improved customer satisfaction scores.",
            metrics={
                "total_revenue": 125000.00,
                "total_expenses": 87500.00,
                "profit_margin": 30.0,
                "transaction_count": 2543,
                "growth_rate": 15.2
            },
            generated_at=datetime(2024, 12, 31, 10, 30),
            status="completed",
            download_url="/api/v1/reports/1/download"
        ),
        ReportResponse(
            id=2,
            title="Quarterly Business Report - Q4 2024",
            report_type="quarterly",
            summary="Excellent quarterly performance with record-breaking revenue and customer acquisition.",
            metrics={
                "total_revenue": 375000.00,
                "total_expenses": 262500.00,
                "profit_margin": 30.0,
                "transaction_count": 7629,
                "growth_rate": 22.1
            },
            generated_at=datetime(2024, 12, 28, 14, 15),
            status="completed",
            download_url="/api/v1/reports/2/download"
        )
    ]
    
    return reports[skip:skip + limit]

@router.get("/{report_id}", response_model=ReportResponse)
async def get_report(
    report_id: int,
    token_data: TokenData = Depends(verify_token)
):
    """Get specific report by ID"""
    
    # Mock data - in real implementation, fetch from database
    if report_id == 1:
        return ReportResponse(
            id=1,
            title="Monthly Business Report - December 2024",
            report_type="monthly",
            summary="Strong performance with 15% growth in revenue and improved customer satisfaction scores.",
            metrics={
                "total_revenue": 125000.00,
                "total_expenses": 87500.00,
                "profit_margin": 30.0,
                "transaction_count": 2543,
                "growth_rate": 15.2,
                "top_categories": [
                    {"category": "Technology", "revenue": 45000.00, "percentage": 36.0},
                    {"category": "Healthcare", "revenue": 32000.00, "percentage": 25.6},
                    {"category": "Finance", "revenue": 28000.00, "percentage": 22.4}
                ],
                "customer_metrics": {
                    "new_customers": 156,
                    "retention_rate": 87.5,
                    "average_satisfaction": 4.3
                }
            },
            generated_at=datetime(2024, 12, 31, 10, 30),
            status="completed",
            download_url="/api/v1/reports/1/download"
        )
    else:
        raise HTTPException(status_code=404, detail="Report not found")

@router.get("/{report_id}/download")
async def download_report(
    report_id: int,
    format: str = "pdf",
    token_data: TokenData = Depends(verify_token)
):
    """Download report in specified format"""
    
    # In real implementation, generate and return file
    return {
        "message": f"Report {report_id} download initiated",
        "format": format,
        "download_url": f"/files/reports/report_{report_id}.{format}"
    }

@router.delete("/{report_id}")
async def delete_report(
    report_id: int,
    token_data: TokenData = Depends(verify_token)
):
    """Delete a report"""
    
    # In real implementation, delete from database
    return {"message": f"Report {report_id} deleted successfully"}

@router.get("/analytics/metrics", response_model=ReportMetrics)
async def get_report_metrics(
    start_date: Optional[date] = None,
    end_date: Optional[date] = None,
    token_data: TokenData = Depends(verify_token)
):
    """Get aggregated metrics for reports"""
    
    # Mock data - in real implementation, calculate from database
    return ReportMetrics(
        total_revenue=375000.00,
        total_expenses=262500.00,
        profit_margin=30.0,
        transaction_count=7629,
        average_transaction_value=49.15,
        top_categories=[
            {"category": "Technology", "revenue": 135000.00, "percentage": 36.0},
            {"category": "Healthcare", "revenue": 96000.00, "percentage": 25.6},
            {"category": "Finance", "revenue": 84000.00, "percentage": 22.4}
        ]
    )
