"""
RAG (Retrieval-Augmented Generation) Engine
Implements semantic search and context enhancement for better AI responses
"""
import os
import json
import asyncio
from typing import List, Dict, Any, Optional, Tuple
import numpy as np
from sentence_transformers import SentenceTransformer
import chromadb
from chromadb.config import Settings
import faiss
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.docstore.document import Document
from config.settings import settings
import logging

logger = logging.getLogger(__name__)

class RAGEngine:
    """RAG engine for semantic search and context enhancement"""
    
    def __init__(self):
        self.embedding_model = None
        self.chroma_client = None
        self.faiss_index = None
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=settings.rag_chunk_size,
            chunk_overlap=settings.rag_chunk_overlap
        )
        self._initialize_components()
    
    def _initialize_components(self):
        """Initialize embedding model and vector databases"""
        try:
            # Initialize embedding model
            self.embedding_model = SentenceTransformer(settings.embeddings_model)
            logger.info(f"Loaded embedding model: {settings.embeddings_model}")
            
            # Initialize ChromaDB
            self.chroma_client = chromadb.PersistentClient(
                path=settings.chroma_persist_directory
            )
            logger.info("ChromaDB initialized successfully")
            
            # Initialize FAISS index
            self._initialize_faiss()
            
        except Exception as e:
            logger.error(f"Error initializing RAG components: {e}")
            self.embedding_model = None
            self.chroma_client = None
    
    def _initialize_faiss(self):
        """Initialize FAISS index for fast similarity search"""
        try:
            # Try to load existing index
            index_path = os.path.join(settings.faiss_index_path, "financial_knowledge.index")
            if os.path.exists(index_path):
                self.faiss_index = faiss.read_index(index_path)
                logger.info("Loaded existing FAISS index")
            else:
                # Create new index
                dimension = 384  # Dimension for all-MiniLM-L6-v2
                self.faiss_index = faiss.IndexFlatIP(dimension)
                logger.info("Created new FAISS index")
                
        except Exception as e:
            logger.error(f"Error initializing FAISS: {e}")
            self.faiss_index = None
    
    async def add_documents(
        self,
        documents: List[str],
        collection_name: str = "financial_knowledge",
        metadata: Optional[List[Dict[str, Any]]] = None
    ) -> bool:
        """Add documents to the knowledge base"""
        
        if not self.embedding_model or not self.chroma_client:
            logger.error("RAG components not initialized")
            return False
        
        try:
            # Split documents into chunks
            chunks = []
            chunk_metadata = []
            
            for i, doc in enumerate(documents):
                doc_chunks = self.text_splitter.split_text(doc)
                chunks.extend(doc_chunks)
                
                # Add metadata for each chunk
                for j, chunk in enumerate(doc_chunks):
                    chunk_meta = {
                        "doc_id": i,
                        "chunk_id": j,
                        "source": metadata[i].get("source", "unknown") if metadata else "unknown",
                        "document_type": metadata[i].get("type", "text") if metadata else "text"
                    }
                    chunk_metadata.append(chunk_meta)
            
            # Generate embeddings
            embeddings = self.embedding_model.encode(chunks)
            
            # Add to ChromaDB
            collection = self.chroma_client.get_or_create_collection(
                name=collection_name,
                metadata={"description": "Financial knowledge base"}
            )
            
            # Generate IDs for chunks
            ids = [f"chunk_{i}" for i in range(len(chunks))]
            
            collection.add(
                embeddings=embeddings.tolist(),
                documents=chunks,
                metadatas=chunk_metadata,
                ids=ids
            )
            
            # Add to FAISS index
            if self.faiss_index:
                self.faiss_index.add(embeddings)
                
                # Save FAISS index
                os.makedirs(settings.faiss_index_path, exist_ok=True)
                faiss.write_index(
                    self.faiss_index,
                    os.path.join(settings.faiss_index_path, f"{collection_name}.index")
                )
            
            logger.info(f"Added {len(chunks)} chunks to knowledge base")
            return True
            
        except Exception as e:
            logger.error(f"Error adding documents to knowledge base: {e}")
            return False
    
    async def search_similar(
        self,
        query: str,
        collection_name: str = "financial_knowledge",
        top_k: int = None,
        similarity_threshold: float = None
    ) -> List[Dict[str, Any]]:
        """Search for similar documents using semantic search"""
        
        if not self.embedding_model or not self.chroma_client:
            logger.error("RAG components not initialized")
            return []
        
        top_k = top_k or settings.rag_top_k
        similarity_threshold = similarity_threshold or settings.rag_similarity_threshold
        
        try:
            # Generate query embedding
            query_embedding = self.embedding_model.encode([query])
            
            # Search in ChromaDB
            collection = self.chroma_client.get_collection(collection_name)
            results = collection.query(
                query_embeddings=query_embedding.tolist(),
                n_results=top_k
            )
            
            # Process results
            similar_docs = []
            for i in range(len(results['documents'][0])):
                doc_data = {
                    "content": results['documents'][0][i],
                    "metadata": results['metadatas'][0][i],
                    "similarity": results['distances'][0][i] if 'distances' in results else 1.0,
                    "id": results['ids'][0][i]
                }
                
                # Filter by similarity threshold
                if doc_data['similarity'] >= similarity_threshold:
                    similar_docs.append(doc_data)
            
            logger.info(f"Found {len(similar_docs)} similar documents for query")
            return similar_docs
            
        except Exception as e:
            logger.error(f"Error searching similar documents: {e}")
            return []
    
    async def enhance_context(
        self,
        query: str,
        collection_name: str = "financial_knowledge",
        max_context_length: int = 2000
    ) -> str:
        """Enhance query context with relevant knowledge"""
        
        # Search for relevant documents
        similar_docs = await self.search_similar(query, collection_name)
        
        if not similar_docs:
            return query
        
        # Build enhanced context
        context_parts = [query]
        context_parts.append("\n\nRelevant Knowledge:")
        
        current_length = len(query) + 20  # Account for added text
        
        for doc in similar_docs:
            doc_text = f"\n- {doc['content']}"
            if current_length + len(doc_text) <= max_context_length:
                context_parts.append(doc_text)
                current_length += len(doc_text)
            else:
                break
        
        enhanced_context = "".join(context_parts)
        logger.info(f"Enhanced context length: {len(enhanced_context)} characters")
        
        return enhanced_context
    
    async def get_knowledge_stats(self, collection_name: str = "financial_knowledge") -> Dict[str, Any]:
        """Get statistics about the knowledge base"""
        
        if not self.chroma_client:
            return {"error": "ChromaDB not initialized"}
        
        try:
            collection = self.chroma_client.get_collection(collection_name)
            count = collection.count()
            
            stats = {
                "total_documents": count,
                "collection_name": collection_name,
                "embedding_model": settings.embeddings_model,
                "chunk_size": settings.rag_chunk_size,
                "chunk_overlap": settings.rag_chunk_overlap
            }
            
            return stats
            
        except Exception as e:
            logger.error(f"Error getting knowledge stats: {e}")
            return {"error": str(e)}
    
    async def initialize_financial_knowledge(self):
        """Initialize the knowledge base with financial documents"""
        
        # Sample financial knowledge documents
        financial_docs = [
            """
            Financial Statement Analysis:
            Financial statements provide crucial insights into a company's financial health.
            Key statements include the income statement, balance sheet, and cash flow statement.
            
            Income Statement Analysis:
            - Revenue growth indicates business expansion
            - Gross margin shows operational efficiency
            - Net margin reflects overall profitability
            
            Balance Sheet Analysis:
            - Current ratio measures short-term liquidity
            - Debt-to-equity ratio indicates financial leverage
            - Return on assets shows asset utilization efficiency
            """,
            
            """
            Key Performance Indicators (KPIs) for Business:
            
            Financial KPIs:
            - Revenue Growth Rate: Measures business expansion
            - Profit Margin: Indicates operational efficiency
            - Cash Flow: Shows liquidity and financial health
            - Return on Investment (ROI): Measures investment effectiveness
            
            Customer KPIs:
            - Customer Acquisition Cost (CAC): Cost to acquire new customers
            - Customer Lifetime Value (CLV): Total value from customer relationship
            - Customer Satisfaction Score: Measures service quality
            - Retention Rate: Indicates customer loyalty
            """,
            
            """
            Fraud Detection in Financial Transactions:
            
            Common Fraud Patterns:
            - Unusual transaction amounts outside normal patterns
            - Rapid succession of transactions
            - Transactions at unusual times or locations
            - Inconsistent merchant categories
            
            Detection Methods:
            - Statistical anomaly detection
            - Machine learning pattern recognition
            - Rule-based systems
            - Behavioral analysis
            
            Risk Indicators:
            - High transaction frequency
            - Unusual geographic patterns
            - Inconsistent purchase behavior
            - Multiple failed authentication attempts
            """,
            
            """
            Sentiment Analysis for Business Intelligence:
            
            Customer Feedback Analysis:
            - Positive sentiment indicates satisfaction
            - Negative sentiment reveals pain points
            - Neutral sentiment may indicate indifference
            
            Applications:
            - Product review analysis
            - Social media monitoring
            - Customer service improvement
            - Brand reputation management
            
            Metrics:
            - Sentiment score distribution
            - Trend analysis over time
            - Category-specific sentiment
            - Correlation with business metrics
            """
        ]
        
        metadata = [
            {"source": "financial_analysis", "type": "guide"},
            {"source": "business_kpis", "type": "reference"},
            {"source": "fraud_detection", "type": "technical"},
            {"source": "sentiment_analysis", "type": "methodology"}
        ]
        
        success = await self.add_documents(financial_docs, "financial_knowledge", metadata)
        
        if success:
            logger.info("Financial knowledge base initialized successfully")
        else:
            logger.error("Failed to initialize financial knowledge base")
        
        return success
    
    def get_collections(self) -> List[str]:
        """Get list of available collections"""
        
        if not self.chroma_client:
            return []
        
        try:
            collections = self.chroma_client.list_collections()
            return [col.name for col in collections]
        except Exception as e:
            logger.error(f"Error getting collections: {e}")
            return []
