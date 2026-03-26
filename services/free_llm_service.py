"""
Free LLM API Service - 100% Free AI Models
"""
import os
import asyncio
from typing import Dict, List, Any, Optional
from config.settings import settings
import logging

logger = logging.getLogger(__name__)

class FreeLLMService:
    """Service for managing free LLM APIs and local models"""
    
    def __init__(self):
        self.available_providers = []
        self._initialize_providers()
    
    def _initialize_providers(self):
        """Initialize available free providers"""
        # Check Groq (Free tier available)
        if settings.groq_api_key:
            self.available_providers.append("groq")
        
        # Check Hugging Face (Free tier available)
        if settings.huggingface_api_key:
            self.available_providers.append("huggingface")
        
        # Check Ollama (Completely free local models)
        if settings.use_local_models:
            self.available_providers.append("ollama")
        
        # Always available: Hugging Face Transformers (local)
        self.available_providers.append("transformers")
        
        logger.info(f"Available free providers: {self.available_providers}")
    
    async def generate_text(self, prompt: str, model_type: str = "auto") -> str:
        """Generate text using free models"""
        try:
            if model_type == "auto":
                # Use best available free provider
                if "groq" in self.available_providers:
                    return await self._groq_generate(prompt)
                elif "ollama" in self.available_providers:
                    return await self._ollama_generate(prompt)
                elif "huggingface" in self.available_providers:
                    return await self._huggingface_generate(prompt)
                else:
                    return await self._transformers_generate(prompt)
            
            elif model_type == "groq" and "groq" in self.available_providers:
                return await self._groq_generate(prompt)
            elif model_type == "ollama" and "ollama" in self.available_providers:
                return await self._ollama_generate(prompt)
            elif model_type == "huggingface" and "huggingface" in self.available_providers:
                return await self._huggingface_generate(prompt)
            else:
                return await self._transformers_generate(prompt)
                
        except Exception as e:
            logger.error(f"Text generation failed: {str(e)}")
            return f"I apologize, but I'm having trouble generating a response right now. Error: {str(e)}"
    
    async def _groq_generate(self, prompt: str) -> str:
        """Generate text using Groq API (Free tier)"""
        try:
            import groq
            
            client = groq.Groq(api_key=settings.groq_api_key)
            
            response = client.chat.completions.create(
                model="llama3-8b-8192",  # Free model
                messages=[{"role": "user", "content": prompt}],
                max_tokens=1000,
                temperature=0.7
            )
            
            return response.choices[0].message.content
            
        except Exception as e:
            logger.error(f"Groq generation failed: {str(e)}")
            return await self._fallback_generate(prompt)
    
    async def _ollama_generate(self, prompt: str) -> str:
        """Generate text using Ollama (Free local models)"""
        try:
            import ollama
            
            response = ollama.generate(
                model=settings.ollama_model,
                prompt=prompt,
                options={'temperature': 0.7}
            )
            
            return response['response']
            
        except Exception as e:
            logger.error(f"Ollama generation failed: {str(e)}")
            return await self._fallback_generate(prompt)
    
    async def _huggingface_generate(self, prompt: str) -> str:
        """Generate text using Hugging Face Inference API (Free tier)"""
        try:
            import requests
            
            API_URL = "https://api-inference.huggingface.co/models/microsoft/DialoGPT-medium"
            headers = {"Authorization": f"Bearer {settings.huggingface_api_key}"}
            
            response = requests.post(
                API_URL,
                headers=headers,
                json={"inputs": prompt}
            )
            
            if response.status_code == 200:
                result = response.json()
                if isinstance(result, list) and len(result) > 0:
                    return result[0].get('generated_text', prompt)
                return str(result)
            else:
                return await self._fallback_generate(prompt)
                
        except Exception as e:
            logger.error(f"Hugging Face generation failed: {str(e)}")
            return await self._fallback_generate(prompt)
    
    async def _transformers_generate(self, prompt: str) -> str:
        """Generate text using local Transformers models (Completely free)"""
        try:
            from transformers import pipeline
            
            # Use a lightweight model for free local inference
            generator = pipeline(
                "text-generation",
                model="microsoft/DialoGPT-small",
                device=-1  # Use CPU
            )
            
            result = generator(
                prompt,
                max_length=150,
                num_return_sequences=1,
                temperature=0.7,
                do_sample=True
            )
            
            return result[0]['generated_text']
            
        except Exception as e:
            logger.error(f"Transformers generation failed: {str(e)}")
            return await self._fallback_generate(prompt)
    
    async def _fallback_generate(self, prompt: str) -> str:
        """Fallback response when all models fail"""
        return f"I received your message: '{prompt[:100]}...' but I'm currently unable to generate a detailed response. Please try again later."
    
    async def get_embeddings(self, texts: List[str]) -> List[List[float]]:
        """Get embeddings using free models"""
        try:
            from sentence_transformers import SentenceTransformer
            
            # Use free sentence transformer model
            model = SentenceTransformer('all-MiniLM-L6-v2')
            embeddings = model.encode(texts)
            
            return embeddings.tolist()
            
        except Exception as e:
            logger.error(f"Embeddings generation failed: {str(e)}")
            # Return dummy embeddings as fallback
            return [[0.0] * 384 for _ in texts]
    
    async def analyze_sentiment(self, text: str) -> Dict[str, Any]:
        """Analyze sentiment using free models"""
        try:
            from transformers import pipeline
            
            # Use free sentiment analysis model
            classifier = pipeline(
                "sentiment-analysis",
                model="cardiffnlp/twitter-roberta-base-sentiment-latest",
                device=-1  # Use CPU
            )
            
            result = classifier(text)
            
            return {
                "sentiment": result[0]["label"],
                "confidence": result[0]["score"],
                "model": "free-roberta"
            }
            
        except Exception as e:
            logger.error(f"Sentiment analysis failed: {str(e)}")
            return {
                "sentiment": "NEUTRAL",
                "confidence": 0.5,
                "model": "fallback"
            }
    
    def get_available_models(self) -> List[Dict[str, Any]]:
        """Get list of available free models"""
        models = []
        
        if "groq" in self.available_providers:
            models.append({
                "name": "Groq Llama3",
                "provider": "groq",
                "model": "llama3-8b-8192",
                "cost": "Free",
                "description": "Fast inference with Llama3 8B model"
            })
        
        if "ollama" in self.available_providers:
            models.append({
                "name": "Ollama Local",
                "provider": "ollama",
                "model": settings.ollama_model,
                "cost": "Free",
                "description": "Local model running on your machine"
            })
        
        if "huggingface" in self.available_providers:
            models.append({
                "name": "Hugging Face DialoGPT",
                "provider": "huggingface",
                "model": "microsoft/DialoGPT-medium",
                "cost": "Free",
                "description": "Conversational AI model"
            })
        
        models.append({
            "name": "Local Transformers",
            "provider": "transformers",
            "model": "microsoft/DialoGPT-small",
            "cost": "Free",
            "description": "Local CPU-based inference"
        })
        
        return models

# Global instance
free_llm_service = FreeLLMService()
