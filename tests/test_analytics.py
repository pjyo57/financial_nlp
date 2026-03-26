"""
Test cases for analytics endpoints
"""
import pytest
from httpx import AsyncClient
from datetime import datetime, timedelta

class TestAnalytics:
    """Test analytics endpoints"""
    
    @pytest.mark.asyncio
    async def test_generate_forecast(self, async_client: AsyncClient, sample_time_series_data):
        """Test forecast generation"""
        request_data = {
            "data": sample_time_series_data,
            "forecast_horizon": 7,
            "model_type": "arima",
            "confidence_interval": 0.95
        }
        
        response = await async_client.post("/api/v1/analytics/forecast", json=request_data)
        assert response.status_code == 200
        data = response.json()
        
        assert "forecast_data" in data
        assert "model_accuracy" in data
        assert "confidence_intervals" in data
        assert "trend_analysis" in data
        assert "seasonal_patterns" in data
        
        assert isinstance(data["forecast_data"], list)
        assert len(data["forecast_data"]) == request_data["forecast_horizon"]
    
    @pytest.mark.asyncio
    async def test_analyze_customer_behavior(self, async_client: AsyncClient, sample_customer_data):
        """Test customer behavior analysis"""
        request_data = {
            "customer_data": sample_customer_data,
            "analysis_type": "segmentation",
            "features": ["purchase_frequency", "avg_order_value", "recency"]
        }
        
        response = await async_client.post("/api/v1/analytics/customer-behavior", json=request_data)
        assert response.status_code == 200
        data = response.json()
        
        assert "segments" in data
        assert "insights" in data
        assert "recommendations" in data
        assert "model_performance" in data
        
        assert isinstance(data["segments"], list)
        assert isinstance(data["insights"], list)
        assert isinstance(data["recommendations"], list)
    
    @pytest.mark.asyncio
    async def test_market_analysis(self, async_client: AsyncClient):
        """Test market analysis"""
        market_data = [
            {
                "date": "2024-01-01",
                "revenue": 100000,
                "market_share": 0.15,
                "competitors": ["CompA", "CompB"],
                "growth_rate": 0.05
            },
            {
                "date": "2024-01-02",
                "revenue": 105000,
                "market_share": 0.16,
                "competitors": ["CompA", "CompB"],
                "growth_rate": 0.06
            }
        ]
        
        request_data = {
            "market_data": market_data,
            "analysis_period": 30,
            "metrics": ["growth_rate", "market_share", "volatility"]
        }
        
        response = await async_client.post("/api/v1/analytics/market-analysis", json=request_data)
        assert response.status_code == 200
        data = response.json()
        
        assert "market_trends" in data
        assert "competitive_analysis" in data
        assert "risk_assessment" in data
        assert "opportunities" in data
    
    @pytest.mark.asyncio
    async def test_get_dashboard_metrics(self, async_client: AsyncClient):
        """Test getting dashboard metrics"""
        response = await async_client.get("/api/v1/analytics/dashboard-metrics")
        assert response.status_code == 200
        data = response.json()
        
        assert "kpi_metrics" in data
        assert "performance_metrics" in data
        assert "trend_indicators" in data
        assert "alerts" in data
        assert "timestamp" in data
    
    @pytest.mark.asyncio
    async def test_generate_performance_report(self, async_client: AsyncClient):
        """Test performance report generation"""
        start_date = datetime.now() - timedelta(days=30)
        end_date = datetime.now()
        
        params = {
            "start_date": start_date.isoformat(),
            "end_date": end_date.isoformat(),
            "report_type": "comprehensive"
        }
        
        response = await async_client.get("/api/v1/analytics/performance-report", params=params)
        assert response.status_code == 200
        data = response.json()
        
        assert "report_summary" in data
        assert "performance_metrics" in data
        assert "trends" in data
        assert "recommendations" in data
    
    @pytest.mark.asyncio
    async def test_detect_anomalies(self, async_client: AsyncClient):
        """Test anomaly detection"""
        params = {
            "metric": "sales",
            "time_window": 7,
            "sensitivity": 0.8
        }
        
        response = await async_client.get("/api/v1/analytics/anomaly-detection", params=params)
        assert response.status_code == 200
        data = response.json()
        
        assert "anomalies" in data
        assert "analysis_period" in data
        assert "sensitivity_level" in data
        assert "timestamp" in data
    
    @pytest.mark.asyncio
    async def test_get_predictive_insights(self, async_client: AsyncClient):
        """Test predictive insights"""
        params = {
            "business_area": "sales",
            "time_horizon": 30
        }
        
        response = await async_client.get("/api/v1/analytics/predictive-insights", params=params)
        assert response.status_code == 200
        data = response.json()
        
        assert "insights" in data
        assert "business_area" in data
        assert "forecast_horizon" in data
        assert "generated_at" in data
    
    @pytest.mark.asyncio
    async def test_custom_analysis(self, async_client: AsyncClient):
        """Test custom analysis"""
        request_data = {
            "data": [
                {"x": 1, "y": 2},
                {"x": 2, "y": 4},
                {"x": 3, "y": 6}
            ],
            "analysis_config": {
                "type": "correlation",
                "features": ["x", "y"],
                "method": "pearson"
            }
        }
        
        response = await async_client.post("/api/v1/analytics/custom-analysis", json=request_data)
        assert response.status_code == 200
        data = response.json()
        
        assert "results" in data
        assert "analysis_type" in data
        assert "timestamp" in data
    
    @pytest.mark.asyncio
    async def test_forecast_different_models(self, async_client: AsyncClient, sample_time_series_data):
        """Test forecasting with different models"""
        models = ["arima", "lstm", "prophet"]
        
        for model in models:
            request_data = {
                "data": sample_time_series_data,
                "forecast_horizon": 5,
                "model_type": model,
                "confidence_interval": 0.95
            }
            
            response = await async_client.post("/api/v1/analytics/forecast", json=request_data)
            assert response.status_code == 200
            data = response.json()
            assert len(data["forecast_data"]) == 5
