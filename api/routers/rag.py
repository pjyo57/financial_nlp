from fastapi import APIRouter, HTTPException, Depends, UploadFile, File
from pydantic import BaseModel, Field
from typing import List, Dict, Any, Optional
from datetime import datetime
import logging
from rag_system.rag_engine import RAGEngine
from config.database import get_db
from sqlalchemy.orm import Session

router = APIRouter(
    prefix="/rag",
    tags=["rag_system"]
)

logger = logging.getLogger(__name__)

class QueryRequest(BaseModel):
    query: str
    context_type: Optional[str] = Field(default="general", description="Context type: general, financial, legal, technical")
    max_results: int = Field(default=5, description="Maximum number of results to return")
    include_sources: bool = Field(default=True, description="Include source documents in response")

class QueryResponse(BaseModel):
    answer: str
    sources: List[Dict[str, Any]]
    confidence_score: float
    context_used: List[str]
    query_time: float

class DocumentUploadRequest(BaseModel):
    title: str
    content: str
    document_type: str = Field(default="text", description="Document type: text, pdf, json, csv")
    metadata: Optional[Dict[str, Any]] = None

class DocumentUploadResponse(BaseModel):
    document_id: str
    status: str
    message: str
    processing_time: float

class KnowledgeBaseInfo(BaseModel):
    total_documents: int
    total_chunks: int
    document_types: List[str]
    last_updated: datetime
    index_size: int

@router.post("/query", response_model=QueryResponse)
async def query_knowledge_base(
    request: QueryRequest,
    db: Session = Depends(get_db)
):
    """
    Query the RAG knowledge base
    """
    try:
        rag_engine = RAGEngine()
        
        # Process query
        result = rag_engine.query(
            query=request.query,
            context_type=request.context_type,
            max_results=request.max_results,
            include_sources=request.include_sources
        )
        
        return QueryResponse(
            answer=result['answer'],
            sources=result['sources'],
            confidence_score=result['confidence_score'],
            context_used=result['context_used'],
            query_time=result['query_time']
        )
        
    except Exception as e:
        logger.error(f"RAG query error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Query failed: {str(e)}")

@router.post("/upload-document", response_model=DocumentUploadResponse)
async def upload_document(
    request: DocumentUploadRequest,
    db: Session = Depends(get_db)
):
    """
    Upload a document to the knowledge base
    """
    try:
        rag_engine = RAGEngine()
        
        # Process and index document
        result = rag_engine.add_document(
            title=request.title,
            content=request.content,
            document_type=request.document_type,
            metadata=request.metadata or {}
        )
        
        return DocumentUploadResponse(
            document_id=result['document_id'],
            status=result['status'],
            message=result['message'],
            processing_time=result['processing_time']
        )
        
    except Exception as e:
        logger.error(f"Document upload error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Document upload failed: {str(e)}")

@router.post("/upload-file")
async def upload_file(
    file: UploadFile = File(...),
    document_type: str = "auto",
    metadata: Optional[str] = None,
    db: Session = Depends(get_db)
):
    """
    Upload a file to the knowledge base
    """
    try:
        rag_engine = RAGEngine()
        
        # Read file content
        content = await file.read()
        
        # Parse metadata if provided
        metadata_dict = {}
        if metadata:
            try:
                import json
                metadata_dict = json.loads(metadata)
            except:
                metadata_dict = {"raw_metadata": metadata}
        
        # Process file
        result = rag_engine.add_file(
            filename=file.filename,
            content=content,
            document_type=document_type,
            metadata=metadata_dict
        )
        
        return {
            "document_id": result['document_id'],
            "filename": file.filename,
            "status": result['status'],
            "message": result['message'],
            "processing_time": result['processing_time']
        }
        
    except Exception as e:
        logger.error(f"File upload error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"File upload failed: {str(e)}")

@router.get("/knowledge-base-info", response_model=KnowledgeBaseInfo)
async def get_knowledge_base_info(db: Session = Depends(get_db)):
    """
    Get information about the knowledge base
    """
    try:
        rag_engine = RAGEngine()
        
        info = rag_engine.get_knowledge_base_info()
        
        return KnowledgeBaseInfo(
            total_documents=info['total_documents'],
            total_chunks=info['total_chunks'],
            document_types=info['document_types'],
            last_updated=info['last_updated'],
            index_size=info['index_size']
        )
        
    except Exception as e:
        logger.error(f"Knowledge base info error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Failed to get knowledge base info: {str(e)}")

@router.get("/documents")
async def list_documents(
    document_type: Optional[str] = None,
    limit: int = 100,
    offset: int = 0,
    db: Session = Depends(get_db)
):
    """
    List documents in the knowledge base
    """
    try:
        rag_engine = RAGEngine()
        
        documents = rag_engine.list_documents(
            document_type=document_type,
            limit=limit,
            offset=offset
        )
        
        return {
            "documents": documents,
            "total": len(documents),
            "limit": limit,
            "offset": offset
        }
        
    except Exception as e:
        logger.error(f"List documents error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Failed to list documents: {str(e)}")

@router.delete("/documents/{document_id}")
async def delete_document(
    document_id: str,
    db: Session = Depends(get_db)
):
    """
    Delete a document from the knowledge base
    """
    try:
        rag_engine = RAGEngine()
        
        result = rag_engine.delete_document(document_id=document_id)
        
        return {
            "message": "Document deleted successfully",
            "document_id": document_id,
            "status": result['status']
        }
        
    except Exception as e:
        logger.error(f"Delete document error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Failed to delete document: {str(e)}")

@router.post("/reindex")
async def reindex_knowledge_base(
    document_type: Optional[str] = None,
    db: Session = Depends(get_db)
):
    """
    Reindex the knowledge base
    """
    try:
        rag_engine = RAGEngine()
        
        result = rag_engine.reindex_knowledge_base(document_type=document_type)
        
        return {
            "message": "Reindexing completed successfully",
            "documents_processed": result['documents_processed'],
            "processing_time": result['processing_time'],
            "status": result['status']
        }
        
    except Exception as e:
        logger.error(f"Reindex error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Reindexing failed: {str(e)}")

@router.get("/search")
async def search_documents(
    query: str,
    document_type: Optional[str] = None,
    limit: int = 10,
    db: Session = Depends(get_db)
):
    """
    Search documents in the knowledge base
    """
    try:
        rag_engine = RAGEngine()
        
        results = rag_engine.search_documents(
            query=query,
            document_type=document_type,
            limit=limit
        )
        
        return {
            "query": query,
            "results": results,
            "total_results": len(results)
        }
        
    except Exception as e:
        logger.error(f"Search error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Search failed: {str(e)}")

@router.post("/optimize-index")
async def optimize_index(db: Session = Depends(get_db)):
    """
    Optimize the vector index for better performance
    """
    try:
        rag_engine = RAGEngine()
        
        result = rag_engine.optimize_index()
        
        return {
            "message": "Index optimization completed",
            "optimization_time": result['optimization_time'],
            "performance_improvement": result['performance_improvement'],
            "status": result['status']
        }
        
    except Exception as e:
        logger.error(f"Index optimization error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Index optimization failed: {str(e)}")

@router.get("/health")
async def health_check():
    """
    Health check for RAG system
    """
    try:
        rag_engine = RAGEngine()
        
        health_status = rag_engine.health_check()
        
        return {
            "status": health_status['status'],
            "components": health_status['components'],
            "timestamp": datetime.now().isoformat()
        }
        
    except Exception as e:
        logger.error(f"Health check error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Health check failed: {str(e)}")
