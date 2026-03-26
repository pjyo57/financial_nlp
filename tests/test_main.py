"""
Test cases for main application endpoints
"""
import pytest
from httpx import AsyncClient

class TestMain:
    """Test main application endpoints"""
    
    @pytest.mark.asyncio
    async def test_health_check(self, async_client: AsyncClient):
        """Test health check endpoint"""
        response = await async_client.get("/health")
        assert response.status_code == 200
        data = response.json()
        
        assert data["status"] == "healthy"
        assert data["version"] == "1.0.0"
    
    @pytest.mark.asyncio
    async def test_root_endpoint(self, async_client: AsyncClient):
        """Test root endpoint"""
        response = await async_client.get("/")
        assert response.status_code == 200
        data = response.json()
        
        assert "message" in data
        assert "version" in data
        assert "documentation" in data
        assert "features" in data
        
        assert data["version"] == "1.0.0"
        assert data["documentation"] == "/docs"
        assert isinstance(data["features"], list)
        assert len(data["features"]) > 0
    
    @pytest.mark.asyncio
    async def test_cors_headers(self, async_client: AsyncClient):
        """Test CORS headers are present"""
        response = await async_client.options("/health")
        assert response.status_code == 200
        
        # Check for CORS headers
        headers = response.headers
        assert "access-control-allow-origin" in headers
        assert "access-control-allow-methods" in headers
        assert "access-control-allow-headers" in headers
    
    @pytest.mark.asyncio
    async def test_api_documentation(self, async_client: AsyncClient):
        """Test API documentation endpoint"""
        response = await async_client.get("/docs")
        assert response.status_code == 200
        
        # Check that we get HTML content (OpenAPI docs)
        assert "text/html" in response.headers.get("content-type", "")
    
    @pytest.mark.asyncio
    async def test_openapi_schema(self, async_client: AsyncClient):
        """Test OpenAPI schema endpoint"""
        response = await async_client.get("/openapi.json")
        assert response.status_code == 200
        
        # Check that we get JSON content
        assert "application/json" in response.headers.get("content-type", "")
        
        data = response.json()
        assert "openapi" in data
        assert "info" in data
        assert "paths" in data
        
        # Check API info
        assert data["info"]["title"] == "Financial NLP Intelligence Platform"
        assert data["info"]["version"] == "1.0.0"
