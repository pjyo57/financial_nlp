"""
Automated Report Generation Service
Uses LLM with RAG for generating comprehensive business reports
"""
import os
import json
from datetime import datetime, date
from typing import List, Dict, Any, Optional
import pandas as pd
from langchain.llms import OpenAI
from langchain.chains.summarize import load_summarize_chain
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.docstore.document import Document
from config.settings import settings
from services.data_processor import DataProcessor
from rag_system.rag_engine import RAGEngine
import logging

logger = logging.getLogger(__name__)

class ReportGenerator:
    """Service for generating automated business reports"""
    
    def __init__(self):
        self.data_processor = DataProcessor()
        self.rag_engine = RAGEngine()
        self.llm = self._initialize_llm()
        
    def _initialize_llm(self):
        """Initialize the language model"""
        try:
            if settings.openai_api_key:
                return OpenAI(
                    openai_api_key=settings.openai_api_key,
                    model_name=settings.openai_model,
                    temperature=0.3
                )
            else:
                logger.warning("OpenAI API key not provided, using mock LLM")
                return None
        except Exception as e:
            logger.error(f"Error initializing LLM: {e}")
            return None
    
    async def generate_report(
        self,
        user_email: str,
        report_type: str,
        start_date: Optional[date] = None,
        end_date: Optional[date] = None,
        categories: Optional[List[str]] = None,
        include_charts: bool = True,
        format: str = "json"
    ) -> Dict[str, Any]:
        """Generate a comprehensive business report"""
        
        logger.info(f"Generating {report_type} report for user: {user_email}")
        
        try:
            # 1. Gather and process data
            data = await self._gather_data(
                user_email, report_type, start_date, end_date, categories
            )
            
            # 2. Analyze data and extract insights
            insights = await self._analyze_data(data)
            
            # 3. Generate report content using LLM
            report_content = await self._generate_report_content(
                data, insights, report_type
            )
            
            # 4. Create visualizations if requested
            charts = []
            if include_charts:
                charts = await self._generate_charts(data)
            
            # 5. Format and save report
            report = await self._format_report(
                report_content, charts, format, user_email
            )
            
            logger.info(f"Report generated successfully for user: {user_email}")
            return report
            
        except Exception as e:
            logger.error(f"Error generating report: {e}")
            raise
    
    async def _gather_data(
        self,
        user_email: str,
        report_type: str,
        start_date: Optional[date],
        end_date: Optional[date],
        categories: Optional[List[str]]
    ) -> Dict[str, Any]:
        """Gather data for report generation"""
        
        # Mock data - in real implementation, fetch from database
        data = {
            "transactions": [
                {
                    "id": 1,
                    "amount": 1250.00,
                    "category": "Technology",
                    "date": "2024-12-01",
                    "type": "revenue"
                },
                {
                    "id": 2,
                    "amount": 875.00,
                    "category": "Healthcare",
                    "date": "2024-12-02",
                    "type": "revenue"
                },
                {
                    "id": 3,
                    "amount": 430.00,
                    "category": "Marketing",
                    "date": "2024-12-03",
                    "type": "expense"
                }
            ],
            "customers": [
                {
                    "id": 1,
                    "acquisition_date": "2024-12-01",
                    "lifetime_value": 2500.00,
                    "satisfaction_score": 4.2
                },
                {
                    "id": 2,
                    "acquisition_date": "2024-12-02",
                    "lifetime_value": 3200.00,
                    "satisfaction_score": 4.5
                }
            ],
            "metrics": {
                "total_revenue": 125000.00,
                "total_expenses": 87500.00,
                "profit_margin": 30.0,
                "customer_count": 2543,
                "average_order_value": 49.15
            }
        }
        
        return data
    
    async def _analyze_data(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """Analyze data to extract insights"""
        
        insights = {
            "revenue_trend": "increasing",
            "top_performing_categories": ["Technology", "Healthcare", "Finance"],
            "customer_satisfaction": "high",
            "growth_rate": 15.2,
            "key_metrics": {
                "profit_margin": data["metrics"]["profit_margin"],
                "customer_retention": 87.5,
                "market_share": 12.3
            },
            "recommendations": [
                "Increase investment in Technology sector",
                "Focus on customer retention programs",
                "Expand Healthcare offerings"
            ]
        }
        
        return insights
    
    async def _generate_report_content(
        self,
        data: Dict[str, Any],
        insights: Dict[str, Any],
        report_type: str
    ) -> str:
        """Generate report content using LLM"""
        
        if not self.llm:
            return self._generate_mock_content(data, insights, report_type)
        
        # Prepare context for LLM
        context = f"""
        Generate a comprehensive {report_type} business report based on the following data:
        
        Financial Data: {json.dumps(data['metrics'], indent=2)}
        Key Insights: {json.dumps(insights, indent=2)}
        
        The report should include:
        1. Executive Summary
        2. Financial Performance Analysis
        3. Key Metrics and KPIs
        4. Customer Analysis
        5. Market Trends
        6. Recommendations
        7. Conclusion
        
        Write in a professional, analytical tone suitable for business executives.
        """
        
        try:
            # Use RAG to enhance context with relevant financial knowledge
            enhanced_context = await self.rag_engine.enhance_context(
                context, "financial_reports"
            )
            
            # Generate content using LLM
            content = self.llm.predict(enhanced_context)
            return content
            
        except Exception as e:
            logger.error(f"Error generating LLM content: {e}")
            return self._generate_mock_content(data, insights, report_type)
    
    def _generate_mock_content(
        self,
        data: Dict[str, Any],
        insights: Dict[str, Any],
        report_type: str
    ) -> str:
        """Generate mock report content"""
        
        return f"""
        # {report_type.capitalize()} Business Report
        
        ## Executive Summary
        This {report_type} report provides a comprehensive analysis of our business performance. 
        We achieved a total revenue of ${data['metrics']['total_revenue']:,.2f} with a 
        profit margin of {data['metrics']['profit_margin']:.1f}%.
        
        ## Financial Performance
        - Total Revenue: ${data['metrics']['total_revenue']:,.2f}
        - Total Expenses: ${data['metrics']['total_expenses']:,.2f}
        - Profit Margin: {data['metrics']['profit_margin']:.1f}%
        - Growth Rate: {insights['growth_rate']:.1f}%
        
        ## Key Insights
        - Revenue trend is {insights['revenue_trend']}
        - Customer satisfaction remains {insights['customer_satisfaction']}
        - Top performing categories: {', '.join(insights['top_performing_categories'])}
        
        ## Recommendations
        {chr(10).join(f"- {rec}" for rec in insights['recommendations'])}
        
        ## Conclusion
        The business shows strong performance with opportunities for continued growth 
        in key sectors. Focus on customer retention and market expansion will drive 
        future success.
        """
    
    async def _generate_charts(self, data: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Generate chart data for visualizations"""
        
        charts = [
            {
                "type": "bar",
                "title": "Revenue by Category",
                "data": {
                    "labels": ["Technology", "Healthcare", "Finance"],
                    "values": [45000, 32000, 28000]
                }
            },
            {
                "type": "line",
                "title": "Monthly Revenue Trend",
                "data": {
                    "labels": ["Oct", "Nov", "Dec"],
                    "values": [105000, 115000, 125000]
                }
            },
            {
                "type": "pie",
                "title": "Expense Distribution",
                "data": {
                    "labels": ["Operations", "Marketing", "Technology"],
                    "values": [40000, 25000, 22500]
                }
            }
        ]
        
        return charts
    
    async def _format_report(
        self,
        content: str,
        charts: List[Dict[str, Any]],
        format: str,
        user_email: str
    ) -> Dict[str, Any]:
        """Format and save the report"""
        
        report_id = f"report_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        
        formatted_report = {
            "id": report_id,
            "content": content,
            "charts": charts,
            "format": format,
            "generated_at": datetime.now().isoformat(),
            "user_email": user_email
        }
        
        # Save to file system
        os.makedirs(settings.report_output_dir, exist_ok=True)
        report_file = os.path.join(settings.report_output_dir, f"{report_id}.json")
        
        with open(report_file, 'w') as f:
            json.dump(formatted_report, f, indent=2)
        
        return formatted_report
    
    def get_report_templates(self) -> List[Dict[str, Any]]:
        """Get available report templates"""
        
        templates = [
            {
                "id": "monthly_standard",
                "name": "Monthly Business Report",
                "description": "Standard monthly performance report",
                "sections": ["Executive Summary", "Financial Performance", "Key Metrics"]
            },
            {
                "id": "quarterly_detailed",
                "name": "Quarterly Detailed Report",
                "description": "Comprehensive quarterly analysis",
                "sections": ["Executive Summary", "Financial Analysis", "Market Trends", "Forecasts"]
            },
            {
                "id": "annual_comprehensive",
                "name": "Annual Comprehensive Report",
                "description": "Full year business review and planning",
                "sections": ["Year in Review", "Performance Analysis", "Strategic Planning"]
            }
        ]
        
        return templates
