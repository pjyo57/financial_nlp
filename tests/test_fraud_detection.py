"""
Test cases for fraud detection endpoints
"""
import pytest
from httpx import AsyncClient
from datetime import datetime

class TestFraudDetection:
    """Test fraud detection endpoints"""
    
    @pytest.mark.asyncio
    async def test_detect_fraud(self, async_client: AsyncClient, sample_transaction_data):
        """Test fraud detection"""
        request_data = {
            "transactions": sample_transaction_data,
            "model_type": "isolation_forest",
            "threshold": 0.5
        }
        
        response = await async_client.post("/api/v1/fraud/detect", json=request_data)
        assert response.status_code == 200
        data = response.json()
        
        assert "total_transactions" in data
        assert "flagged_transactions" in data
        assert "fraud_rate" in data
        assert "results" in data
        assert "model_performance" in data
        
        assert data["total_transactions"] == len(sample_transaction_data)
        assert isinstance(data["results"], list)
        assert len(data["results"]) == len(sample_transaction_data)
        
        # Check result structure
        for result in data["results"]:
            assert "transaction_id" in result
            assert "is_fraud" in result
            assert "fraud_score" in result
            assert "risk_level" in result
            assert "reasons" in result
            assert "recommendations" in result
    
    @pytest.mark.asyncio
    async def test_detect_fraud_different_models(self, async_client: AsyncClient, sample_transaction_data):
        """Test fraud detection with different models"""
        models = ["isolation_forest", "one_class_svm", "autoencoder"]
        
        for model in models:
            request_data = {
                "transactions": sample_transaction_data,
                "model_type": model,
                "threshold": 0.5
            }
            
            response = await async_client.post("/api/v1/fraud/detect", json=request_data)
            assert response.status_code == 200
            data = response.json()
            assert data["total_transactions"] == len(sample_transaction_data)
    
    @pytest.mark.asyncio
    async def test_get_available_models(self, async_client: AsyncClient):
        """Test getting available fraud detection models"""
        response = await async_client.get("/api/v1/fraud/models")
        assert response.status_code == 200
        data = response.json()
        assert isinstance(data, list)
        
        # Check that we have at least some models
        assert len(data) > 0
        
        # Check model structure
        for model in data:
            assert "name" in model
            assert "description" in model
            assert "accuracy" in model or "performance" in model
    
    @pytest.mark.asyncio
    async def test_get_fraud_statistics(self, async_client: AsyncClient):
        """Test getting fraud statistics"""
        response = await async_client.get("/api/v1/fraud/statistics")
        assert response.status_code == 200
        data = response.json()
        
        # Check statistics structure
        assert "total_transactions" in data
        assert "fraud_detected" in data
        assert "fraud_rate" in data
        assert "model_accuracy" in data
        assert "trends" in data
    
    @pytest.mark.asyncio
    async def test_submit_feedback(self, async_client: AsyncClient):
        """Test submitting fraud detection feedback"""
        feedback_data = {
            "transaction_id": "tx_001",
            "is_fraud": True,
            "feedback_notes": "Confirmed fraudulent transaction"
        }
        
        response = await async_client.post("/api/v1/fraud/feedback", json=feedback_data)
        assert response.status_code == 200
        data = response.json()
        
        assert data["message"] == "Feedback submitted successfully"
        assert data["transaction_id"] == feedback_data["transaction_id"]
        assert "timestamp" in data
    
    @pytest.mark.asyncio
    async def test_get_fraud_alerts(self, async_client: AsyncClient):
        """Test getting fraud alerts"""
        response = await async_client.get("/api/v1/fraud/alerts")
        assert response.status_code == 200
        data = response.json()
        
        assert isinstance(data, list)
        
        # Check alert structure if any alerts exist
        if data:
            for alert in data:
                assert "alert_id" in alert
                assert "severity" in alert
                assert "message" in alert
                assert "timestamp" in alert
    
    @pytest.mark.asyncio
    async def test_fraud_detection_edge_cases(self, async_client: AsyncClient):
        """Test fraud detection with edge cases"""
        # Empty transactions
        request_data = {
            "transactions": [],
            "model_type": "isolation_forest",
            "threshold": 0.5
        }
        
        response = await async_client.post("/api/v1/fraud/detect", json=request_data)
        assert response.status_code == 200
        data = response.json()
        assert data["total_transactions"] == 0
        assert data["flagged_transactions"] == 0
        assert data["fraud_rate"] == 0
        
        # Single transaction
        single_transaction = [{
            "transaction_id": "tx_single",
            "amount": 1000.0,
            "timestamp": "2024-01-01T10:00:00Z",
            "user_id": "user_001",
            "merchant_id": "merchant_001",
            "category": "grocery",
            "location": "New York",
            "payment_method": "credit_card",
            "description": "Test transaction"
        }]
        
        request_data = {
            "transactions": single_transaction,
            "model_type": "isolation_forest",
            "threshold": 0.5
        }
        
        response = await async_client.post("/api/v1/fraud/detect", json=request_data)
        assert response.status_code == 200
        data = response.json()
        assert data["total_transactions"] == 1
