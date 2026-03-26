"""
AI Chatbot Service for Customer Support
Uses advanced NLP techniques including RAG, fine-tuning, and prompting
"""
import json
import asyncio
from datetime import datetime
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass
from enum import Enum
import re
from config.settings import settings
from rag_system.rag_engine import RAGEngine
from services.sentiment_analyzer import SentimentAnalyzer
import logging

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

class PromptTemplate:
    """Templates for different prompting techniques"""
    
    # Chain-of-Thought prompting
    COT_TEMPLATE = """
    Let me think through this step by step:
    
    Question: {question}
    
    Step 1: Understanding the context
    {context}
    
    Step 2: Analyzing the key components
    {analysis}
    
    Step 3: Providing a comprehensive answer
    {answer}
    """
    
    # Few-shot prompting
    FEW_SHOT_TEMPLATE = """
    Here are some examples of how to handle similar questions:
    
    Example 1:
    Q: {example_q1}
    A: {example_a1}
    
    Example 2:
    Q: {example_q2}
    A: {example_a2}
    
    Now, please answer this question:
    Q: {question}
    A: """
    
    # Zero-shot prompting
    ZERO_SHOT_TEMPLATE = """
    You are a helpful financial assistant. Please provide a clear, accurate, and professional response to the following question:
    
    Question: {question}
    
    Context: {context}
    
    Response: """

class FinancialChatbot:
    """AI-powered chatbot for financial customer support"""
    
    def __init__(self):
        self.rag_engine = RAGEngine()
        self.sentiment_analyzer = SentimentAnalyzer()
        self.conversation_history: Dict[str, List[ChatMessage]] = {}
        self.prompt_templates = PromptTemplate()
        
    async def chat(
        self,
        user_input: str,
        session_id: str = "default",
        user_context: Optional[Dict[str, Any]] = None,
        prompting_technique: str = "zero_shot"
    ) -> Dict[str, Any]:
        """Process user input and generate response"""
        
        logger.info(f"Processing chat message for session: {session_id}")
        
        try:
            # 1. Analyze user sentiment
            sentiment = await self.sentiment_analyzer.analyze_text(user_input)
            
            # 2. Detect intent and extract entities
            intent = await self._detect_intent(user_input)
            entities = await self._extract_entities(user_input)
            
            # 3. Retrieve relevant context using RAG
            context = await self.rag_engine.enhance_context(
                user_input, "financial_knowledge"
            )
            
            # 4. Generate response using selected prompting technique
            response = await self._generate_response(
                user_input, context, intent, entities, prompting_technique
            )
            
            # 5. Store conversation history
            await self._store_conversation(session_id, user_input, response, sentiment)
            
            return {
                "response": response,
                "intent": intent,
                "entities": entities,
                "sentiment": sentiment,
                "session_id": session_id,
                "timestamp": datetime.now().isoformat(),
                "confidence": 0.95
            }
            
        except Exception as e:
            logger.error(f"Error processing chat message: {e}")
            return {
                "response": "I apologize, but I'm having trouble processing your request right now. Please try again.",
                "error": str(e),
                "session_id": session_id,
                "timestamp": datetime.now().isoformat()
            }
    
    async def _detect_intent(self, user_input: str) -> str:
        """Detect user intent from input"""
        
        # Intent patterns (in real implementation, use trained NLP model)
        intent_patterns = {
            "account_balance": [
                r"balance", r"account.*balance", r"how much.*account",
                r"current.*balance", r"check.*balance"
            ],
            "transaction_history": [
                r"transaction", r"purchase", r"payment", r"history",
                r"what.*bought", r"recent.*activity"
            ],
            "bill_payment": [
                r"pay.*bill", r"payment.*due", r"bill.*due",
                r"make.*payment", r"pay.*invoice"
            ],
            "fraud_report": [
                r"fraud", r"unauthorized", r"suspicious", r"not.*recognize",
                r"didn't.*make", r"stolen.*card"
            ],
            "customer_support": [
                r"help", r"support", r"problem", r"issue",
                r"complaint", r"can't.*access"
            ],
            "investment_advice": [
                r"invest", r"stocks", r"portfolio", r"market",
                r"financial.*advice", r"should.*buy"
            ],
            "loan_inquiry": [
                r"loan", r"credit", r"mortgage", r"borrow",
                r"interest.*rate", r"apply.*loan"
            ]
        }
        
        user_lower = user_input.lower()
        
        for intent, patterns in intent_patterns.items():
            for pattern in patterns:
                if re.search(pattern, user_lower):
                    return intent
        
        return "general_inquiry"
    
    async def _extract_entities(self, user_input: str) -> Dict[str, List[str]]:
        """Extract entities from user input"""
        
        entities = {
            "amounts": [],
            "dates": [],
            "account_types": [],
            "merchants": [],
            "locations": []
        }
        
        # Extract monetary amounts
        amount_pattern = r'\$?(\d+(?:,\d+)*(?:\.\d{2})?)'
        amounts = re.findall(amount_pattern, user_input)
        entities["amounts"] = amounts
        
        # Extract dates (simple patterns)
        date_patterns = [
            r'\d{1,2}/\d{1,2}/\d{4}',
            r'\d{1,2}-\d{1,2}-\d{4}',
            r'yesterday|today|tomorrow',
            r'last\s+week|this\s+week|next\s+week',
            r'last\s+month|this\s+month|next\s+month'
        ]
        
        for pattern in date_patterns:
            dates = re.findall(pattern, user_input.lower())
            entities["dates"].extend(dates)
        
        # Extract account types
        account_types = [
            "checking", "savings", "credit", "debit", "investment",
            "retirement", "401k", "ira", "business"
        ]
        
        for acc_type in account_types:
            if acc_type in user_input.lower():
                entities["account_types"].append(acc_type)
        
        return entities
    
    async def _generate_response(
        self,
        user_input: str,
        context: str,
        intent: str,
        entities: Dict[str, List[str]],
        prompting_technique: str = "zero_shot"
    ) -> str:
        """Generate response using specified prompting technique"""
        
        # Select appropriate response based on intent
        if intent == "account_balance":
            return await self._handle_balance_inquiry(user_input, entities)
        elif intent == "transaction_history":
            return await self._handle_transaction_inquiry(user_input, entities)
        elif intent == "fraud_report":
            return await self._handle_fraud_report(user_input, entities)
        elif intent == "investment_advice":
            return await self._handle_investment_advice(user_input, context, prompting_technique)
        elif intent == "loan_inquiry":
            return await self._handle_loan_inquiry(user_input, entities)
        else:
            return await self._handle_general_inquiry(user_input, context, prompting_technique)
    
    async def _handle_balance_inquiry(self, user_input: str, entities: Dict[str, List[str]]) -> str:
        """Handle account balance inquiries"""
        
        # Mock balance data
        account_balances = {
            "checking": 2450.75,
            "savings": 8923.50,
            "credit": 1200.00,
            "investment": 15750.25
        }
        
        account_type = entities["account_types"][0] if entities["account_types"] else "checking"
        balance = account_balances.get(account_type, 0.00)
        
        return f"Your current {account_type} account balance is ${balance:,.2f}. Is there anything specific you'd like to know about your account?"
    
    async def _handle_transaction_inquiry(self, user_input: str, entities: Dict[str, List[str]]) -> str:
        """Handle transaction history inquiries"""
        
        # Mock transaction data
        recent_transactions = [
            {"date": "2024-01-15", "amount": -45.67, "merchant": "Starbucks", "category": "Food & Dining"},
            {"date": "2024-01-14", "amount": -87.23, "merchant": "Shell Gas Station", "category": "Gas"},
            {"date": "2024-01-13", "amount": 2500.00, "merchant": "Salary Deposit", "category": "Income"},
            {"date": "2024-01-12", "amount": -125.00, "merchant": "Electric Company", "category": "Utilities"}
        ]
        
        response = "Here are your recent transactions:\n\n"
        for tx in recent_transactions:
            amount_str = f"${abs(tx['amount']):,.2f}"
            if tx['amount'] < 0:
                response += f"• {tx['date']}: -{amount_str} - {tx['merchant']} ({tx['category']})\n"
            else:
                response += f"• {tx['date']}: +{amount_str} - {tx['merchant']} ({tx['category']})\n"
        
        response += "\nWould you like more details about any specific transaction?"
        return response
    
    async def _handle_fraud_report(self, user_input: str, entities: Dict[str, List[str]]) -> str:
        """Handle fraud reports"""
        
        return """I understand you're reporting a potentially fraudulent transaction. This is serious and I'm here to help.

Please provide the following information:
1. Date and amount of the suspicious transaction
2. Merchant name if available
3. Any additional details you remember

In the meantime, I'm immediately:
- Flagging your account for review
- Monitoring for similar suspicious activity
- Preparing to issue a temporary freeze if needed

Your account security is our top priority. Would you like me to connect you with our fraud specialist team right away?"""
    
    async def _handle_investment_advice(self, user_input: str, context: str, prompting_technique: str) -> str:
        """Handle investment advice using advanced prompting"""
        
        if prompting_technique == "chain_of_thought":
            return self.prompt_templates.COT_TEMPLATE.format(
                question=user_input,
                context="The user is asking about investment options. I need to consider their risk tolerance, investment timeline, and financial goals.",
                analysis="Key factors include diversification, risk vs return, market conditions, and long-term growth potential.",
                answer="I recommend starting with a diversified portfolio that matches your risk tolerance. Consider index funds for beginners, as they offer broad market exposure with lower fees. However, I strongly recommend consulting with a qualified financial advisor for personalized investment advice based on your specific situation."
            )
        
        elif prompting_technique == "few_shot":
            return self.prompt_templates.FEW_SHOT_TEMPLATE.format(
                example_q1="Should I invest in stocks or bonds?",
                example_a1="The choice depends on your risk tolerance and timeline. Stocks offer higher growth potential but more volatility, while bonds provide stability with lower returns.",
                example_q2="How much should I invest in retirement?",
                example_a2="A common guideline is to save 10-15% of your income for retirement, but this varies based on your age, current savings, and retirement goals.",
                question=user_input
            )
        
        else:  # zero_shot
            return self.prompt_templates.ZERO_SHOT_TEMPLATE.format(
                question=user_input,
                context=context
            )
    
    async def _handle_loan_inquiry(self, user_input: str, entities: Dict[str, List[str]]) -> str:
        """Handle loan inquiries"""
        
        return """I can help you with information about our loan products. We offer:

• Personal Loans: 5.99% - 24.99% APR
• Home Mortgages: Competitive rates starting at 6.25%
• Auto Loans: As low as 3.99% APR
• Business Loans: Flexible terms available

To get started, I'll need to know:
1. Type of loan you're interested in
2. Loan amount needed
3. Intended use of funds

Pre-qualification is available online and won't affect your credit score. Would you like me to help you start an application or connect you with a loan specialist?"""
    
    async def _handle_general_inquiry(self, user_input: str, context: str, prompting_technique: str) -> str:
        """Handle general inquiries"""
        
        return f"""Thank you for your question. Based on the information available and your inquiry about "{user_input}", I can provide assistance with:

• Account management and balance inquiries
• Transaction history and spending analysis
• Bill payments and transfers
• Investment guidance and portfolio reviews
• Loan applications and credit information
• Fraud protection and security concerns

How can I specifically help you today? Feel free to ask about any of these topics or anything else related to your financial needs."""
    
    async def _store_conversation(
        self,
        session_id: str,
        user_input: str,
        response: str,
        sentiment: Dict[str, Any]
    ):
        """Store conversation in history"""
        
        if session_id not in self.conversation_history:
            self.conversation_history[session_id] = []
        
        # Add user message
        self.conversation_history[session_id].append(
            ChatMessage(
                content=user_input,
                message_type=ChatMessageType.USER,
                timestamp=datetime.now(),
                metadata={"sentiment": sentiment}
            )
        )
        
        # Add assistant response
        self.conversation_history[session_id].append(
            ChatMessage(
                content=response,
                message_type=ChatMessageType.ASSISTANT,
                timestamp=datetime.now(),
                metadata={"generated": True}
            )
        )
    
    def get_conversation_history(self, session_id: str) -> List[Dict[str, Any]]:
        """Get conversation history for a session"""
        
        if session_id not in self.conversation_history:
            return []
        
        history = []
        for message in self.conversation_history[session_id]:
            history.append({
                "content": message.content,
                "type": message.message_type.value,
                "timestamp": message.timestamp.isoformat(),
                "metadata": message.metadata
            })
        
        return history
    
    def get_active_sessions(self) -> List[str]:
        """Get list of active chat sessions"""
        return list(self.conversation_history.keys())
    
    async def clear_session(self, session_id: str) -> bool:
        """Clear conversation history for a session"""
        if session_id in self.conversation_history:
            del self.conversation_history[session_id]
            return True
        return False
