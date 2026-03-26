"""
Test configuration and fixtures
"""
import pytest
import asyncio
from httpx import AsyncClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from config.database import Base, get_db
from api.main import app

# Test database URL
SQLALCHEMY_DATABASE_URL = "sqlite:///:memory:"

# Test database engine
engine = create_engine(
    SQLALCHEMY_DATABASE_URL,
    connect_args={"check_same_thread": False},
    poolclass=StaticPool,
)

# Test database session
TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

def override_get_db():
    """Override database dependency for testing"""
    try:
        db = TestingSessionLocal()
        yield db
    finally:
        db.close()

# Override the database dependency
app.dependency_overrides[get_db] = override_get_db

@pytest.fixture(scope="session")
def event_loop():
    """Create an instance of the default event loop for the test session."""
    loop = asyncio.get_event_loop_policy().new_event_loop()
    yield loop
    loop.close()

@pytest.fixture(scope="session")
async def async_client():
    """Create an async test client"""
    # Create test database tables
    Base.metadata.create_all(bind=engine)
    
    async with AsyncClient(app=app, base_url="http://test") as ac:
        yield ac
    
    # Clean up
    Base.metadata.drop_all(bind=engine)

@pytest.fixture
def test_db():
    """Create a test database session"""
    Base.metadata.create_all(bind=engine)
    db = TestingSessionLocal()
    try:
        yield db
    finally:
        db.close()
        Base.metadata.drop_all(bind=engine)

@pytest.fixture
def sample_user_data():
    """Sample user data for testing"""
    return {
        "username": "testuser",
        "email": "test@example.com",
        "password": "testpassword123",
        "full_name": "Test User"
    }

@pytest.fixture
def sample_transaction_data():
    """Sample transaction data for testing"""
    return [
        {
            "transaction_id": "tx_001",
            "amount": 100.50,
            "timestamp": "2024-01-01T10:00:00Z",
            "user_id": "user_001",
            "merchant_id": "merchant_001",
            "category": "grocery",
            "location": "New York",
            "payment_method": "credit_card",
            "description": "Grocery shopping"
        },
        {
            "transaction_id": "tx_002",
            "amount": 5000.00,
            "timestamp": "2024-01-01T15:30:00Z",
            "user_id": "user_002",
            "merchant_id": "merchant_002",
            "category": "electronics",
            "location": "Online",
            "payment_method": "debit_card",
            "description": "Laptop purchase"
        }
    ]

@pytest.fixture
def sample_time_series_data():
    """Sample time series data for testing"""
    from datetime import datetime, timedelta
    
    base_date = datetime(2024, 1, 1)
    data = []
    
    for i in range(30):
        data.append({
            "timestamp": base_date + timedelta(days=i),
            "value": 1000 + (i * 10) + (i % 7) * 50,  # Trend with weekly seasonality
            "category": "sales"
        })
    
    return data

@pytest.fixture
def sample_customer_data():
    """Sample customer data for testing"""
    return [
        {
            "customer_id": "cust_001",
            "purchase_frequency": 5,
            "avg_order_value": 150.0,
            "recency": 5,
            "total_spent": 750.0,
            "segments": ["regular"]
        },
        {
            "customer_id": "cust_002",
            "purchase_frequency": 15,
            "avg_order_value": 300.0,
            "recency": 2,
            "total_spent": 4500.0,
            "segments": ["premium"]
        }
    ]

@pytest.fixture
def sample_documents():
    """Sample documents for RAG testing"""
    return [
        {
            "title": "Financial Report Q1 2024",
            "content": "The company showed strong performance in Q1 2024 with revenue growth of 15% year-over-year. Key metrics include increased customer acquisition and improved profit margins.",
            "document_type": "financial_report",
            "metadata": {"quarter": "Q1", "year": "2024"}
        },
        {
            "title": "Customer Service Guidelines",
            "content": "Our customer service team should always prioritize customer satisfaction. Key principles include active listening, empathy, and providing timely solutions.",
            "document_type": "policy",
            "metadata": {"department": "customer_service"}
        }
    ]
