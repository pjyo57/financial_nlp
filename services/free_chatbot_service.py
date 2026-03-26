"""
Free AI Chatbot Service - No paid APIs required
"""
import json
import asyncio
from datetime import datetime
from typing import List, Dict, Any, Optional
from dataclasses import dataclass
from enum import Enum
import logging
from config.settings import settings
from services.free_llm_service import free_llm_service

logger = logging.getLogger(__name__)

class ChatMessageType(Enum):
    USER = "user"
    ASSISTANT = "assistant"
    SYSTEM = "system"

@dataclass
class ChatMessage:
    content: str
    message_type: ChatMessageType
    timestamp: datetime
    metadata: Optional[Dict[str, Any]] = None

class FreeChatbotService:
    """Free AI Chatbot Service using only free resources"""
    
    def __init__(self):
        self.conversation_history = {}
        self.system_prompts = {
            "default": "You are a helpful financial assistant. Provide accurate and helpful information about financial topics, business analysis, and customer support.",
            "financial": "You are a financial expert. Help users with financial analysis, investment advice, and business intelligence.",
            "support": "You are a customer support agent. Be empathetic, helpful, and solution-oriented.",
            "technical": "You are a technical expert in financial technology. Help with technical questions and data analysis."
        }
        self.conversation_patterns = {
            "greeting": ["hello", "hi", "hey", "good morning", "good afternoon"],
            "help": ["help", "support", "assist", "guide"],
            "financial": ["money", "investment", "stock", "finance", "budget", "loan"],
            "technical": ["api", "code", "error", "bug", "system"],
            "goodbye": ["bye", "goodbye", "see you", "farewell"]
        }
    
    async def chat(self, message: str, user_id: str, conversation_type: str = "default") -> Dict[str, Any]:
        """
        Process chat message using free AI models
        """
        try:
            # Initialize conversation if new user
            if user_id not in self.conversation_history:
                self.conversation_history[user_id] = []
            
            # Add user message
            self.conversation_history[user_id].append(ChatMessage(
                content=message,
                message_type=ChatMessageType.USER,
                timestamp=datetime.now()
            ))
            
            # Keep only last 10 messages for context
            if len(self.conversation_history[user_id]) > 10:
                self.conversation_history[user_id] = self.conversation_history[user_id][-10:]
            
            # Detect conversation pattern
            detected_pattern = self._detect_pattern(message)
            
            # Build context
            context = self._build_context(user_id, conversation_type, detected_pattern)
            
            # Generate response using free models
            response = await self._generate_response(message, context, detected_pattern)
            
            # Add assistant response
            self.conversation_history[user_id].append(ChatMessage(
                content=response,
                message_type=ChatMessageType.ASSISTANT,
                timestamp=datetime.now()
            ))
            
            # Analyze sentiment
            sentiment = await free_llm_service.analyze_sentiment(message)
            
            return {
                "response": response,
                "user_id": user_id,
                "conversation_type": conversation_type,
                "detected_pattern": detected_pattern,
                "sentiment": sentiment,
                "timestamp": datetime.now().isoformat(),
                "model_used": "free_llm_service",
                "conversation_length": len(self.conversation_history[user_id])
            }
            
        except Exception as e:
            logger.error(f"Chat processing failed: {str(e)}")
            return {
                "response": "I apologize, but I'm having trouble processing your message right now. Please try again.",
                "user_id": user_id,
                "error": str(e),
                "timestamp": datetime.now().isoformat()
            }
    
    def _detect_pattern(self, message: str) -> str:
        """Detect conversation pattern from message"""
        message_lower = message.lower()
        
        for pattern, keywords in self.conversation_patterns.items():
            if any(keyword in message_lower for keyword in keywords):
                return pattern
        
        return "general"
    
    def _build_context(self, user_id: str, conversation_type: str, pattern: str) -> str:
        """Build conversation context"""
        system_prompt = self.system_prompts.get(conversation_type, self.system_prompts["default"])
        
        # Get recent history
        history = self.conversation_history.get(user_id, [])
        recent_messages = history[-5:]
        
        context_parts = [system_prompt]
        
        # Add pattern-specific context
        if pattern == "financial":
            context_parts.append("Focus on providing financial advice and analysis.")
        elif pattern == "technical":
            context_parts.append("Focus on technical aspects and provide detailed explanations.")
        elif pattern == "support":
            context_parts.append("Be empathetic and solution-oriented.")
        
        # Add conversation history
        for msg in recent_messages[:-1]:  # Exclude current message
            if msg.message_type == ChatMessageType.USER:
                context_parts.append(f"User: {msg.content}")
            elif msg.message_type == ChatMessageType.ASSISTANT:
                context_parts.append(f"Assistant: {msg.content}")
        
        return "\n".join(context_parts)
    
    async def _generate_response(self, message: str, context: str, pattern: str) -> str:
        """Generate response using free AI models"""
        try:
            # Build prompt based on pattern
            if pattern == "greeting":
                prompt = f"{context}\n\nUser: {message}\nAssistant: Hello! I'm your financial assistant. How can I help you today?"
            elif pattern == "goodbye":
                prompt = f"{context}\n\nUser: {message}\nAssistant: Thank you for chatting with me! Feel free to return anytime if you have more questions."
            elif pattern == "help":
                prompt = f"{context}\n\nUser: {message}\nAssistant: I'm here to help! I can assist with financial questions, investment advice, budgeting, market analysis, and more. What would you like to know?"
            else:
                prompt = f"{context}\n\nUser: {message}\nAssistant:"
            
            # Generate response using free models
            response = await free_llm_service.generate_text(prompt, model_type="auto")
            
            # Clean response
            response = self._clean_response(response)
            
            return response
            
        except Exception as e:
            logger.error(f"Response generation failed: {str(e)}")
            return self._get_fallback_response(message, pattern)
    
    def _clean_response(self, response: str) -> str:
        """Clean and format response"""
        # Remove potential prompt artifacts
        response = response.replace("Assistant:", "").strip()
        response = response.replace("User:", "").strip()
        
        # Ensure response is not empty
        if not response:
            return "I understand your message, but I'm having trouble formulating a response right now. Could you please rephrase your question?"
        
        # Limit response length
        if len(response) > 1000:
            response = response[:1000] + "..."
        
        return response
    
    def _get_fallback_response(self, message: str, pattern: str) -> str:
        """Get fallback response when AI fails"""
        fallback_responses = {
            "greeting": "Hello! I'm your financial assistant. How can I help you today?",
            "goodbye": "Thank you for chatting with me! Have a great day!",
            "help": "I'm here to help with financial questions, investment advice, budgeting, and market analysis. What would you like to know?",
            "financial": "I can help you with financial analysis and advice. What specific financial topic are you interested in?",
            "technical": "I can assist with technical questions related to financial technology. What technical issue are you facing?",
            "general": f"I received your message about '{message[:50]}...' and I'm here to help. Could you please provide more details?"
        }
        
        return fallback_responses.get(pattern, fallback_responses["general"])
    
    async def get_conversation_history(self, user_id: str) -> List[Dict[str, Any]]:
        """Get conversation history"""
        history = self.conversation_history.get(user_id, [])
        return [
            {
                "content": msg.content,
                "type": msg.message_type.value,
                "timestamp": msg.timestamp.isoformat(),
                "metadata": msg.metadata
            }
            for msg in history
        ]
    
    async def clear_conversation(self, user_id: str) -> Dict[str, Any]:
        """Clear conversation history"""
        if user_id in self.conversation_history:
            del self.conversation_history[user_id]
        
        return {
            "message": "Conversation history cleared",
            "user_id": user_id,
            "timestamp": datetime.now().isoformat()
        }
    
    async def get_chatbot_info(self) -> Dict[str, Any]:
        """Get chatbot information"""
        return {
            "service": "Free AI Chatbot",
            "available_models": free_llm_service.get_available_models(),
            "conversation_types": list(self.system_prompts.keys()),
            "supported_patterns": list(self.conversation_patterns.keys()),
            "features": [
                "Multi-turn conversations",
                "Context-aware responses",
                "Sentiment analysis",
                "Pattern detection",
                "100% Free AI models",
                "Financial expertise",
                "Technical support"
            ],
            "active_conversations": len(self.conversation_history),
            "cost": "Free"
        }
    
    async def get_conversation_summary(self, user_id: str) -> Dict[str, Any]:
        """Get conversation summary"""
        history = self.conversation_history.get(user_id, [])
        
        if not history:
            return {
                "summary": "No conversation history available",
                "message_count": 0
            }
        
        try:
            # Build conversation text
            conversation_text = ""
            for msg in history:
                conversation_text += f"{msg.message_type.value}: {msg.content}\n"
            
            # Generate summary
            summary_prompt = f"""
            Summarize this conversation between a user and financial assistant:
            
            {conversation_text}
            
            Summary:
            """
            
            summary = await free_llm_service.generate_text(summary_prompt)
            
            return {
                "summary": summary,
                "message_count": len(history),
                "start_time": history[0].timestamp.isoformat() if history else None,
                "end_time": history[-1].timestamp.isoformat() if history else None
            }
            
        except Exception as e:
            logger.error(f"Summary generation failed: {str(e)}")
            return {
                "summary": f"Conversation with {len(history)} messages covering various topics",
                "message_count": len(history),
                "error": str(e)
            }

# Global instance
free_chatbot_service = FreeChatbotService()
