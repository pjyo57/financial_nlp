"""
Test cases for authentication endpoints
"""
import pytest
from httpx import AsyncClient

class TestAuth:
    """Test authentication endpoints"""
    
    @pytest.mark.asyncio
    async def test_register_user(self, async_client: AsyncClient, sample_user_data):
        """Test user registration"""
        response = await async_client.post("/api/v1/auth/register", json=sample_user_data)
        assert response.status_code == 201
        data = response.json()
        assert data["username"] == sample_user_data["username"]
        assert data["email"] == sample_user_data["email"]
        assert "user_id" in data
        assert "access_token" in data
        assert "token_type" in data
    
    @pytest.mark.asyncio
    async def test_register_duplicate_user(self, async_client: AsyncClient, sample_user_data):
        """Test registering duplicate user"""
        # First registration
        await async_client.post("/api/v1/auth/register", json=sample_user_data)
        
        # Second registration with same email
        response = await async_client.post("/api/v1/auth/register", json=sample_user_data)
        assert response.status_code == 400
        data = response.json()
        assert "already exists" in data["detail"].lower()
    
    @pytest.mark.asyncio
    async def test_login_user(self, async_client: AsyncClient, sample_user_data):
        """Test user login"""
        # Register user first
        await async_client.post("/api/v1/auth/register", json=sample_user_data)
        
        # Login
        login_data = {
            "username": sample_user_data["username"],
            "password": sample_user_data["password"]
        }
        response = await async_client.post("/api/v1/auth/login", data=login_data)
        assert response.status_code == 200
        data = response.json()
        assert "access_token" in data
        assert "token_type" in data
        assert data["token_type"] == "bearer"
    
    @pytest.mark.asyncio
    async def test_login_invalid_credentials(self, async_client: AsyncClient):
        """Test login with invalid credentials"""
        login_data = {
            "username": "nonexistent",
            "password": "wrongpassword"
        }
        response = await async_client.post("/api/v1/auth/login", data=login_data)
        assert response.status_code == 401
        data = response.json()
        assert "incorrect" in data["detail"].lower()
    
    @pytest.mark.asyncio
    async def test_get_current_user(self, async_client: AsyncClient, sample_user_data):
        """Test getting current user information"""
        # Register and login
        await async_client.post("/api/v1/auth/register", json=sample_user_data)
        login_data = {
            "username": sample_user_data["username"],
            "password": sample_user_data["password"]
        }
        login_response = await async_client.post("/api/v1/auth/login", data=login_data)
        token = login_response.json()["access_token"]
        
        # Get current user
        headers = {"Authorization": f"Bearer {token}"}
        response = await async_client.get("/api/v1/auth/me", headers=headers)
        assert response.status_code == 200
        data = response.json()
        assert data["username"] == sample_user_data["username"]
        assert data["email"] == sample_user_data["email"]
    
    @pytest.mark.asyncio
    async def test_get_current_user_unauthorized(self, async_client: AsyncClient):
        """Test getting current user without authentication"""
        response = await async_client.get("/api/v1/auth/me")
        assert response.status_code == 401
    
    @pytest.mark.asyncio
    async def test_logout_user(self, async_client: AsyncClient, sample_user_data):
        """Test user logout"""
        # Register and login
        await async_client.post("/api/v1/auth/register", json=sample_user_data)
        login_data = {
            "username": sample_user_data["username"],
            "password": sample_user_data["password"]
        }
        login_response = await async_client.post("/api/v1/auth/login", data=login_data)
        token = login_response.json()["access_token"]
        
        # Logout
        headers = {"Authorization": f"Bearer {token}"}
        response = await async_client.post("/api/v1/auth/logout", headers=headers)
        assert response.status_code == 200
        data = response.json()
        assert data["message"] == "Successfully logged out"
