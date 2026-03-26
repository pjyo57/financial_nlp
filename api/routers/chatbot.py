"""
Chatbot API Router
"""
from fastapi import APIRouter, Depends, HTTPException, BackgroundTasks
from pydantic import BaseModel
from typing import List, Dict, Any, Optional
from datetime import datetime
from api.routers.auth import verify_token, TokenData
from services.chatbot import FinancialChatbot
import uuid

router = APIRouter()

# Initialize chatbot service
chatbot_service = FinancialChatbot()

# Pydantic models
class ChatMessage(BaseModel):
    message: str
    session_id: Optional[str] = None
    prompting_technique: Optional[str] = "zero_shot"
    context: Optional[Dict[str, Any]] = None

class ChatResponse(BaseModel):
    response: str
    session_id: str
    intent: str
    entities: Dict[str, List[str]]
    sentiment: Dict[str, Any]
    confidence: float
    timestamp: datetime

class ChatSession(BaseModel):
    session_id: str
    created_at: datetime
    message_count: int
    last_activity: datetime

class ChatHistoryResponse(BaseModel):
    session_id: str
    messages: List[Dict[str, Any]]
    total_messages: int

# Routes
@router.post("/chat", response_model=ChatResponse)
async def chat_with_bot(
    message: ChatMessage,
    token_data: TokenData = Depends(verify_token)
):
    """Send message to chatbot and get response"""
    
    # Generate session ID if not provided
    session_id = message.session_id or str(uuid.uuid4())
    
    try:
        # Process message with chatbot
        response = await chatbot_service.chat(
            user_input=message.message,
            session_id=session_id,
            user_context=message.context,
            prompting_technique=message.prompting_technique
        )
        
        return ChatResponse(
            response=response["response"],
            session_id=response["session_id"],
            intent=response["intent"],
            entities=response["entities"],
            sentiment=response["sentiment"],
            confidence=response["confidence"],
            timestamp=datetime.fromisoformat(response["timestamp"])
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing chat message: {str(e)}")

@router.get("/sessions", response_model=List[ChatSession])
async def get_chat_sessions(
    token_data: TokenData = Depends(verify_token)
):
    """Get list of active chat sessions"""
    
    try:
        sessions = chatbot_service.get_active_sessions()
        
        # Create mock session data
        session_list = []
        for session_id in sessions:
            history = chatbot_service.get_conversation_history(session_id)
            session_list.append(ChatSession(
                session_id=session_id,
                created_at=datetime.fromisoformat(history[0]["timestamp"]) if history else datetime.now(),
                message_count=len(history),
                last_activity=datetime.fromisoformat(history[-1]["timestamp"]) if history else datetime.now()
            ))
        
        return session_list
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error retrieving chat sessions: {str(e)}")

@router.get("/sessions/{session_id}/history", response_model=ChatHistoryResponse)
async def get_chat_history(
    session_id: str,
    token_data: TokenData = Depends(verify_token)
):
    """Get chat history for a specific session"""
    
    try:
        history = chatbot_service.get_conversation_history(session_id)
        
        return ChatHistoryResponse(
            session_id=session_id,
            messages=history,
            total_messages=len(history)
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error retrieving chat history: {str(e)}")

@router.delete("/sessions/{session_id}")
async def clear_chat_session(
    session_id: str,
    token_data: TokenData = Depends(verify_token)
):
    """Clear chat history for a specific session"""
    
    try:
        success = await chatbot_service.clear_session(session_id)
        
        if success:
            return {"message": f"Chat session {session_id} cleared successfully"}
        else:
            raise HTTPException(status_code=404, detail="Session not found")
            
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error clearing chat session: {str(e)}")

@router.get("/intents")
async def get_supported_intents(
    token_data: TokenData = Depends(verify_token)
):
    """Get list of supported intents"""
    
    intents = [
        {
            "intent": "account_balance",
            "description": "Check account balance",
            "examples": ["What's my balance?", "Check my account balance"]
        },
        {
            "intent": "transaction_history",
            "description": "View transaction history",
            "examples": ["Show my transactions", "What did I buy recently?"]
        },
        {
            "intent": "bill_payment",
            "description": "Pay bills",
            "examples": ["Pay my electricity bill", "Make a payment"]
        },
        {
            "intent": "fraud_report",
            "description": "Report fraudulent activity",
            "examples": ["I didn't make this transaction", "Report fraud"]
        },
        {
            "intent": "customer_support",
            "description": "General customer support",
            "examples": ["I need help", "Contact support"]
        },
        {
            "intent": "investment_advice",
            "description": "Investment guidance",
            "examples": ["Should I invest in stocks?", "Investment advice"]
        },
        {
            "intent": "loan_inquiry",
            "description": "Loan information",
            "examples": ["Apply for a loan", "Loan rates"]
        }
    ]
    
    return {"intents": intents}

@router.get("/prompting-techniques")
async def get_prompting_techniques(
    token_data: TokenData = Depends(verify_token)
):
    """Get available prompting techniques"""
    
    techniques = [
        {
            "technique": "zero_shot",
            "description": "Zero-shot prompting without examples",
            "use_case": "General queries and standard responses"
        },
        {
            "technique": "few_shot",
            "description": "Few-shot prompting with examples",
            "use_case": "Complex queries requiring context"
        },
        {
            "technique": "chain_of_thought",
            "description": "Chain-of-thought reasoning",
            "use_case": "Multi-step problem solving"
        }
    ]
    
    return {"techniques": techniques}

@router.post("/bulk-chat")
async def bulk_chat(
    messages: List[ChatMessage],
    token_data: TokenData = Depends(verify_token)
):
    """Process multiple chat messages at once"""
    
    try:
        responses = []
        
        for message in messages:
            session_id = message.session_id or str(uuid.uuid4())
            
            response = await chatbot_service.chat(
                user_input=message.message,
                session_id=session_id,
                user_context=message.context,
                prompting_technique=message.prompting_technique
            )
            
            responses.append({
                "input_message": message.message,
                "response": response["response"],
                "session_id": session_id,
                "intent": response["intent"],
                "confidence": response["confidence"]
            })
        
        return {
            "total_messages": len(messages),
            "responses": responses
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing bulk chat: {str(e)}")

@router.get("/statistics")
async def get_chat_statistics(
    token_data: TokenData = Depends(verify_token)
):
    """Get chatbot usage statistics"""
    
    try:
        # Mock statistics - in real implementation, fetch from database
        stats = {
            "total_sessions": len(chatbot_service.get_active_sessions()),
            "total_messages": sum(
                len(chatbot_service.get_conversation_history(session_id)) 
                for session_id in chatbot_service.get_active_sessions()
            ),
            "average_session_length": 8.5,
            "most_common_intents": [
                {"intent": "account_balance", "count": 45},
                {"intent": "transaction_history", "count": 32},
                {"intent": "customer_support", "count": 28},
                {"intent": "investment_advice", "count": 21}
            ],
            "user_satisfaction": 4.2,
            "response_time_avg": 0.8
        }
        
        return stats
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error retrieving statistics: {str(e)}")

@router.post("/feedback")
async def submit_chat_feedback(
    feedback: Dict[str, Any],
    token_data: TokenData = Depends(verify_token)
):
    """Submit feedback about chatbot responses"""
    
    try:
        # Mock feedback storage - in real implementation, store in database
        feedback_data = {
            "session_id": feedback.get("session_id"),
            "message_id": feedback.get("message_id"),
            "rating": feedback.get("rating"),
            "comment": feedback.get("comment"),
            "timestamp": datetime.now().isoformat(),
            "user_email": token_data.email
        }
        
        # In real implementation, store feedback and use for model improvement
        
        return {
            "message": "Feedback submitted successfully",
            "feedback_id": str(uuid.uuid4())
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error submitting feedback: {str(e)}")
