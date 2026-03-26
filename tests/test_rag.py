"""
Test cases for RAG system endpoints
"""
import pytest
from httpx import AsyncClient
import json

class TestRAGSystem:
    """Test RAG system endpoints"""
    
    @pytest.mark.asyncio
    async def test_query_knowledge_base(self, async_client: AsyncClient):
        """Test querying the knowledge base"""
        request_data = {
            "query": "What are the key financial metrics for Q1 2024?",
            "context_type": "financial",
            "max_results": 5,
            "include_sources": True
        }
        
        response = await async_client.post("/api/v1/rag/query", json=request_data)
        assert response.status_code == 200
        data = response.json()
        
        assert "answer" in data
        assert "sources" in data
        assert "confidence_score" in data
        assert "context_used" in data
        assert "query_time" in data
        
        assert isinstance(data["answer"], str)
        assert isinstance(data["sources"], list)
        assert isinstance(data["confidence_score"], float)
        assert 0 <= data["confidence_score"] <= 1
    
    @pytest.mark.asyncio
    async def test_upload_document(self, async_client: AsyncClient, sample_documents):
        """Test uploading a document"""
        document = sample_documents[0]
        
        response = await async_client.post("/api/v1/rag/upload-document", json=document)
        assert response.status_code == 200
        data = response.json()
        
        assert "document_id" in data
        assert "status" in data
        assert "message" in data
        assert "processing_time" in data
        
        assert data["status"] == "success"
        assert len(data["document_id"]) > 0
    
    @pytest.mark.asyncio
    async def test_get_knowledge_base_info(self, async_client: AsyncClient):
        """Test getting knowledge base information"""
        response = await async_client.get("/api/v1/rag/knowledge-base-info")
        assert response.status_code == 200
        data = response.json()
        
        assert "total_documents" in data
        assert "total_chunks" in data
        assert "document_types" in data
        assert "last_updated" in data
        assert "index_size" in data
        
        assert isinstance(data["total_documents"], int)
        assert isinstance(data["total_chunks"], int)
        assert isinstance(data["document_types"], list)
        assert data["total_documents"] >= 0
        assert data["total_chunks"] >= 0
    
    @pytest.mark.asyncio
    async def test_list_documents(self, async_client: AsyncClient):
        """Test listing documents"""
        response = await async_client.get("/api/v1/rag/documents")
        assert response.status_code == 200
        data = response.json()
        
        assert "documents" in data
        assert "total" in data
        assert "limit" in data
        assert "offset" in data
        
        assert isinstance(data["documents"], list)
        assert isinstance(data["total"], int)
        assert data["limit"] == 100  # default limit
        assert data["offset"] == 0   # default offset
    
    @pytest.mark.asyncio
    async def test_search_documents(self, async_client: AsyncClient):
        """Test searching documents"""
        params = {
            "query": "financial report",
            "limit": 10
        }
        
        response = await async_client.get("/api/v1/rag/search", params=params)
        assert response.status_code == 200
        data = response.json()
        
        assert "query" in data
        assert "results" in data
        assert "total_results" in data
        
        assert data["query"] == params["query"]
        assert isinstance(data["results"], list)
        assert isinstance(data["total_results"], int)
    
    @pytest.mark.asyncio
    async def test_reindex_knowledge_base(self, async_client: AsyncClient):
        """Test reindexing the knowledge base"""
        response = await async_client.post("/api/v1/rag/reindex")
        assert response.status_code == 200
        data = response.json()
        
        assert "message" in data
        assert "documents_processed" in data
        assert "processing_time" in data
        assert "status" in data
        
        assert data["status"] == "success"
        assert isinstance(data["documents_processed"], int)
        assert isinstance(data["processing_time"], float)
    
    @pytest.mark.asyncio
    async def test_optimize_index(self, async_client: AsyncClient):
        """Test optimizing the index"""
        response = await async_client.post("/api/v1/rag/optimize-index")
        assert response.status_code == 200
        data = response.json()
        
        assert "message" in data
        assert "optimization_time" in data
        assert "performance_improvement" in data
        assert "status" in data
        
        assert data["status"] == "success"
        assert isinstance(data["optimization_time"], float)
    
    @pytest.mark.asyncio
    async def test_health_check(self, async_client: AsyncClient):
        """Test RAG system health check"""
        response = await async_client.get("/api/v1/rag/health")
        assert response.status_code == 200
        data = response.json()
        
        assert "status" in data
        assert "components" in data
        assert "timestamp" in data
        
        assert data["status"] in ["healthy", "unhealthy", "degraded"]
        assert isinstance(data["components"], dict)
    
    @pytest.mark.asyncio
    async def test_query_different_context_types(self, async_client: AsyncClient):
        """Test querying with different context types"""
        context_types = ["general", "financial", "legal", "technical"]
        
        for context_type in context_types:
            request_data = {
                "query": "What are the main benefits?",
                "context_type": context_type,
                "max_results": 3,
                "include_sources": True
            }
            
            response = await async_client.post("/api/v1/rag/query", json=request_data)
            assert response.status_code == 200
            data = response.json()
            assert "answer" in data
            assert "sources" in data
    
    @pytest.mark.asyncio
    async def test_upload_multiple_documents(self, async_client: AsyncClient, sample_documents):
        """Test uploading multiple documents"""
        document_ids = []
        
        for document in sample_documents:
            response = await async_client.post("/api/v1/rag/upload-document", json=document)
            assert response.status_code == 200
            data = response.json()
            assert data["status"] == "success"
            document_ids.append(data["document_id"])
        
        # Verify documents were uploaded
        response = await async_client.get("/api/v1/rag/knowledge-base-info")
        data = response.json()
        assert data["total_documents"] >= len(sample_documents)
    
    @pytest.mark.asyncio
    async def test_delete_document(self, async_client: AsyncClient, sample_documents):
        """Test deleting a document"""
        # First upload a document
        document = sample_documents[0]
        upload_response = await async_client.post("/api/v1/rag/upload-document", json=document)
        document_id = upload_response.json()["document_id"]
        
        # Then delete it
        response = await async_client.delete(f"/api/v1/rag/documents/{document_id}")
        assert response.status_code == 200
        data = response.json()
        
        assert data["message"] == "Document deleted successfully"
        assert data["document_id"] == document_id
        assert data["status"] == "success"
