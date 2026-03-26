"""
Streamlit Dashboard for Financial NLP Platform
Interactive UI for all platform features
"""
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import json
import asyncio
import requests
from typing import Dict, Any, List

# Set page config
st.set_page_config(
    page_title="Financial NLP Intelligence Platform",
    page_icon="💰",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .feature-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1.5rem;
        border-radius: 10px;
        color: white;
        margin: 1rem 0;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
    }
    .metric-card {
        background: #f8f9fa;
        padding: 1rem;
        border-radius: 8px;
        border-left: 4px solid #1f77b4;
        margin: 0.5rem 0;
    }
    .success-alert {
        background: #d4edda;
        border: 1px solid #c3e6cb;
        color: #155724;
        padding: 1rem;
        border-radius: 5px;
        margin: 1rem 0;
    }
    .warning-alert {
        background: #fff3cd;
        border: 1px solid #ffeaa7;
        color: #856404;
        padding: 1rem;
        border-radius: 5px;
        margin: 1rem 0;
    }
    .danger-alert {
        background: #f8d7da;
        border: 1px solid #f5c6cb;
        color: #721c24;
        padding: 1rem;
        border-radius: 5px;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if 'chat_history' not in st.session_state:
    st.session_state.chat_history = []
if 'user_authenticated' not in st.session_state:
    st.session_state.user_authenticated = False

def main():
    """Main dashboard function"""
    
    # Header
    st.markdown('<h1 class="main-header">💰 Financial NLP Intelligence Platform</h1>', unsafe_allow_html=True)
    
    # Sidebar navigation
    st.sidebar.title("🔧 Navigation")
    page = st.sidebar.selectbox(
        "Choose a feature:",
        [
            "🏠 Dashboard Overview",
            "📊 Report Generation",
            "🤖 AI Chatbot",
            "💭 Sentiment Analysis",
            "🔍 Fraud Detection",
            "📈 Predictive Analytics",
            "🧠 RAG Knowledge Base",
            "⚙️ Model Management"
        ]
    )
    
    # Page routing
    if page == "🏠 Dashboard Overview":
        show_dashboard_overview()
    elif page == "📊 Report Generation":
        show_report_generation()
    elif page == "🤖 AI Chatbot":
        show_chatbot()
    elif page == "💭 Sentiment Analysis":
        show_sentiment_analysis()
    elif page == "🔍 Fraud Detection":
        show_fraud_detection()
    elif page == "📈 Predictive Analytics":
        show_predictive_analytics()
    elif page == "🧠 RAG Knowledge Base":
        show_rag_system()
    elif page == "⚙️ Model Management":
        show_model_management()

def show_dashboard_overview():
    """Display dashboard overview"""
    
    st.header("📊 Platform Overview")
    
    # Key metrics
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric(
            label="Total Transactions",
            value="15,234",
            delta="↗️ +12.3%"
        )
    
    with col2:
        st.metric(
            label="Fraud Detected",
            value="43",
            delta="↘️ -8.5%"
        )
    
    with col3:
        st.metric(
            label="Customer Satisfaction",
            value="94.2%",
            delta="↗️ +2.1%"
        )
    
    with col4:
        st.metric(
            label="Report Generation",
            value="156",
            delta="↗️ +18.7%"
        )
    
    # Charts
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("📈 Transaction Volume Trend")
        
        # Generate sample data
        dates = pd.date_range(start='2024-01-01', periods=30, freq='D')
        volumes = np.random.randint(400, 600, 30) + np.linspace(0, 100, 30)
        
        fig = px.line(
            x=dates,
            y=volumes,
            title="Daily Transaction Volume",
            labels={'x': 'Date', 'y': 'Transaction Count'}
        )
        fig.update_layout(showlegend=False)
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.subheader("🎯 Fraud Detection Accuracy")
        
        # Generate sample data
        metrics = ['Precision', 'Recall', 'F1-Score', 'Accuracy']
        values = [0.94, 0.92, 0.93, 0.95]
        
        fig = px.bar(
            x=metrics,
            y=values,
            title="Model Performance Metrics",
            color=values,
            color_continuous_scale='Blues'
        )
        fig.update_layout(showlegend=False)
        st.plotly_chart(fig, use_container_width=True)
    
    # Recent alerts
    st.subheader("🚨 Recent Alerts")
    
    alerts_data = [
        {"Time": "2024-01-15 14:30", "Type": "Fraud Alert", "Severity": "High", "Description": "Suspicious transaction pattern detected"},
        {"Time": "2024-01-15 13:45", "Type": "System Alert", "Severity": "Medium", "Description": "RAG knowledge base updated"},
        {"Time": "2024-01-15 12:20", "Type": "Performance", "Severity": "Low", "Description": "Model retrained with new data"},
        {"Time": "2024-01-15 11:15", "Type": "Fraud Alert", "Severity": "Critical", "Description": "Account temporarily frozen"},
    ]
    
    df_alerts = pd.DataFrame(alerts_data)
    
    # Color code by severity
    def highlight_severity(row):
        if row['Severity'] == 'Critical':
            return ['background-color: #f8d7da'] * len(row)
        elif row['Severity'] == 'High':
            return ['background-color: #fff3cd'] * len(row)
        elif row['Severity'] == 'Medium':
            return ['background-color: #cce5ff'] * len(row)
        else:
            return ['background-color: #d4edda'] * len(row)
    
    st.dataframe(
        df_alerts.style.apply(highlight_severity, axis=1),
        use_container_width=True,
        hide_index=True
    )

def show_report_generation():
    """Display report generation interface"""
    
    st.header("📊 Automated Report Generation")
    
    col1, col2 = st.columns([1, 2])
    
    with col1:
        st.subheader("📋 Report Configuration")
        
        # Report type selection
        report_type = st.selectbox(
            "Report Type",
            ["Monthly Report", "Quarterly Report", "Annual Report", "Custom Report"]
        )
        
        # Date range
        start_date = st.date_input("Start Date", datetime.now() - timedelta(days=30))
        end_date = st.date_input("End Date", datetime.now())
        
        # Categories
        categories = st.multiselect(
            "Categories",
            ["Technology", "Healthcare", "Finance", "Retail", "Manufacturing", "Services"],
            default=["Technology", "Healthcare", "Finance"]
        )
        
        # Options
        include_charts = st.checkbox("Include Charts", value=True)
        include_forecasts = st.checkbox("Include Forecasts", value=True)
        
        # Format
        format_type = st.selectbox(
            "Output Format",
            ["PDF", "HTML", "JSON", "Excel"]
        )
        
        # Generate button
        if st.button("🚀 Generate Report", type="primary"):
            with st.spinner("Generating report..."):
                # Simulate report generation
                import time
                time.sleep(3)
                
                st.success("✅ Report generated successfully!")
                
                # Mock download link
                st.markdown(
                    f'<a href="#" class="success-alert">📥 Download {report_type} ({format_type})</a>',
                    unsafe_allow_html=True
                )
    
    with col2:
        st.subheader("📈 Report Preview")
        
        # Mock report data
        report_data = {
            "Executive Summary": {
                "Total Revenue": "$375,000",
                "Growth Rate": "15.2%",
                "Customer Satisfaction": "94.2%",
                "Key Insight": "Strong performance across all sectors with significant growth in Technology and Healthcare."
            },
            "Financial Metrics": {
                "Revenue": 375000,
                "Expenses": 262500,
                "Profit": 112500,
                "Margin": "30.0%"
            },
            "Top Performing Categories": [
                {"Category": "Technology", "Revenue": 135000, "Growth": "18.5%"},
                {"Category": "Healthcare", "Revenue": 96000, "Growth": "12.3%"},
                {"Category": "Finance", "Revenue": 84000, "Growth": "9.7%"}
            ]
        }
        
        # Display executive summary
        st.write("**Executive Summary:**")
        st.write(report_data["Executive Summary"]["Key Insight"])
        
        # Display metrics
        col_a, col_b, col_c = st.columns(3)
        
        with col_a:
            st.metric("Revenue", report_data["Executive Summary"]["Total Revenue"])
        
        with col_b:
            st.metric("Growth Rate", report_data["Executive Summary"]["Growth Rate"])
        
        with col_c:
            st.metric("Satisfaction", report_data["Executive Summary"]["Customer Satisfaction"])
        
        # Chart
        if include_charts:
            categories_df = pd.DataFrame(report_data["Top Performing Categories"])
            
            fig = px.bar(
                categories_df,
                x='Category',
                y='Revenue',
                title="Revenue by Category",
                color='Revenue',
                color_continuous_scale='Blues'
            )
            st.plotly_chart(fig, use_container_width=True)
    
    # Recent reports
    st.subheader("📋 Recent Reports")
    
    recent_reports = [
        {"Report": "Monthly Report - December 2024", "Date": "2024-12-31", "Status": "Completed", "Downloads": 15},
        {"Report": "Quarterly Report - Q4 2024", "Date": "2024-12-28", "Status": "Completed", "Downloads": 23},
        {"Report": "Annual Report - 2024", "Date": "2024-12-30", "Status": "In Progress", "Downloads": 0},
        {"Report": "Custom Report - Technology Sector", "Date": "2024-12-29", "Status": "Completed", "Downloads": 8}
    ]
    
    df_reports = pd.DataFrame(recent_reports)
    st.dataframe(df_reports, use_container_width=True, hide_index=True)

def show_chatbot():
    """Display chatbot interface"""
    
    st.header("🤖 AI Financial Assistant")
    
    # Chat interface
    st.subheader("💬 Chat with our AI Assistant")
    
    # Display chat history
    for message in st.session_state.chat_history:
        with st.chat_message(message["role"]):
            st.write(message["content"])
    
    # Chat input
    user_input = st.chat_input("Ask me anything about your finances...")
    
    if user_input:
        # Add user message to history
        st.session_state.chat_history.append({"role": "user", "content": user_input})
        
        # Display user message
        with st.chat_message("user"):
            st.write(user_input)
        
        # Generate AI response (mock)
        ai_response = generate_ai_response(user_input)
        
        # Add AI response to history
        st.session_state.chat_history.append({"role": "assistant", "content": ai_response})
        
        # Display AI response
        with st.chat_message("assistant"):
            st.write(ai_response)
    
    # Sidebar with chat options
    with st.sidebar:
        st.subheader("🎛️ Chat Options")
        
        # Prompting technique
        prompting_technique = st.selectbox(
            "Prompting Technique",
            ["Zero-shot", "Few-shot", "Chain-of-thought"]
        )
        
        # Clear chat
        if st.button("🗑️ Clear Chat"):
            st.session_state.chat_history = []
            st.rerun()
        
        # Chat statistics
        st.subheader("📊 Chat Statistics")
        st.metric("Total Messages", len(st.session_state.chat_history))
        st.metric("User Messages", len([m for m in st.session_state.chat_history if m["role"] == "user"]))
        st.metric("AI Responses", len([m for m in st.session_state.chat_history if m["role"] == "assistant"]))

def generate_ai_response(user_input: str) -> str:
    """Generate AI response (mock implementation)"""
    
    # Simple response based on keywords
    user_lower = user_input.lower()
    
    if "balance" in user_lower:
        return "Your current checking account balance is $2,450.75. Your savings account has $8,923.50. Would you like to see transaction details?"
    
    elif "transaction" in user_lower or "history" in user_lower:
        return """Here are your recent transactions:
        • Jan 15: -$45.67 - Starbucks (Food & Dining)
        • Jan 14: -$87.23 - Shell Gas Station (Gas)
        • Jan 13: +$2,500.00 - Salary Deposit (Income)
        • Jan 12: -$125.00 - Electric Company (Utilities)
        
        Would you like more details about any specific transaction?"""
    
    elif "invest" in user_lower or "investment" in user_lower:
        return """Based on your financial profile, here are some investment suggestions:
        
        1. **Diversified Index Funds** - Low-cost, broad market exposure
        2. **Target-Date Funds** - Automatic rebalancing based on retirement timeline
        3. **Individual Stocks** - Higher risk, potential for higher returns
        
        Your current portfolio allocation: 60% stocks, 30% bonds, 10% cash.
        
        Would you like specific recommendations based on your risk tolerance?"""
    
    elif "fraud" in user_lower or "suspicious" in user_lower:
        return """I take security concerns very seriously. I'm immediately:
        
        • Flagging your account for review
        • Analyzing recent transactions for anomalies
        • Preparing to issue temporary security measures
        
        Can you provide more details about the suspicious activity? (Date, amount, merchant)
        
        In the meantime, I recommend:
        - Monitor your account closely
        - Change your passwords
        - Enable two-factor authentication"""
    
    elif "help" in user_lower or "support" in user_lower:
        return """I'm here to help! I can assist you with:
        
        🏦 **Account Management**
        - Check balances and transaction history
        - Transfer funds between accounts
        - Set up alerts and notifications
        
        💰 **Financial Planning**
        - Investment advice and portfolio review
        - Budgeting and expense tracking
        - Retirement planning guidance
        
        🔒 **Security**
        - Fraud detection and prevention
        - Account security settings
        - Report suspicious activity
        
        What would you like help with today?"""
    
    else:
        return f"""I understand you're asking about "{user_input}". I'm here to help with all your financial needs including:
        
        • Account balances and transactions
        • Investment guidance
        • Fraud prevention
        • Financial planning
        • Bill payments and transfers
        
        Could you be more specific about what you'd like to know?"""

def show_sentiment_analysis():
    """Display sentiment analysis interface"""
    
    st.header("💭 Sentiment Analysis")
    
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.subheader("📝 Analyze Text")
        
        # Text input
        text_input = st.text_area(
            "Enter text for sentiment analysis:",
            height=150,
            placeholder="Enter customer feedback, reviews, or any text..."
        )
        
        # Analysis options
        include_emotions = st.checkbox("Include Emotion Analysis", value=True)
        include_aspects = st.checkbox("Include Aspect Analysis", value=True)
        
        # Analyze button
        if st.button("🔍 Analyze Sentiment", type="primary"):
            if text_input:
                with st.spinner("Analyzing sentiment..."):
                    # Mock sentiment analysis
                    import time
                    time.sleep(2)
                    
                    # Mock results
                    sentiment_result = {
                        "sentiment": "positive",
                        "score": 0.87,
                        "confidence": 0.92,
                        "emotions": {
                            "joy": 0.65,
                            "trust": 0.58,
                            "anticipation": 0.42,
                            "sadness": 0.12,
                            "anger": 0.08,
                            "fear": 0.05
                        },
                        "aspects": {
                            "service_quality": "positive",
                            "product_features": "positive",
                            "pricing": "neutral",
                            "user_experience": "positive"
                        },
                        "keywords": ["excellent", "service", "satisfied", "quality", "recommend"]
                    }
                    
                    # Display results
                    st.subheader("📊 Analysis Results")
                    
                    # Sentiment score
                    sentiment_color = "green" if sentiment_result["sentiment"] == "positive" else "red" if sentiment_result["sentiment"] == "negative" else "gray"
                    st.markdown(f'<div class="metric-card"><strong>Sentiment:</strong> <span style="color:{sentiment_color}">{sentiment_result["sentiment"].title()}</span> (Score: {sentiment_result["score"]:.2f})</div>', unsafe_allow_html=True)
                    
                    # Emotions
                    if include_emotions:
                        st.write("**Emotions:**")
                        emotions_df = pd.DataFrame(list(sentiment_result["emotions"].items()), columns=["Emotion", "Score"])
                        
                        fig = px.bar(
                            emotions_df,
                            x="Emotion",
                            y="Score",
                            title="Emotion Analysis",
                            color="Score",
                            color_continuous_scale="RdYlBu_r"
                        )
                        st.plotly_chart(fig, use_container_width=True)
                    
                    # Aspects
                    if include_aspects:
                        st.write("**Aspect Analysis:**")
                        for aspect, sentiment in sentiment_result["aspects"].items():
                            aspect_color = "green" if sentiment == "positive" else "red" if sentiment == "negative" else "gray"
                            st.markdown(f'• {aspect.replace("_", " ").title()}: <span style="color:{aspect_color}">{sentiment.title()}</span>', unsafe_allow_html=True)
                    
                    # Keywords
                    st.write("**Key Words:**")
                    st.write(", ".join(sentiment_result["keywords"]))
            else:
                st.warning("Please enter some text to analyze.")
    
    with col2:
        st.subheader("📊 Sentiment Trends")
        
        # Generate mock trend data
        dates = pd.date_range(start='2024-01-01', periods=30, freq='D')
        sentiment_scores = np.random.normal(0.6, 0.2, 30)
        sentiment_scores = np.clip(sentiment_scores, 0, 1)
        
        fig = px.line(
            x=dates,
            y=sentiment_scores,
            title="Daily Sentiment Trend",
            labels={'x': 'Date', 'y': 'Sentiment Score'},
            range_y=[0, 1]
        )
        fig.add_hline(y=0.5, line_dash="dash", line_color="gray", annotation_text="Neutral")
        st.plotly_chart(fig, use_container_width=True)
        
        # Sentiment distribution
        st.subheader("📈 Sentiment Distribution")
        
        sentiment_dist = {
            "Positive": 65,
            "Neutral": 25,
            "Negative": 10
        }
        
        fig = px.pie(
            values=list(sentiment_dist.values()),
            names=list(sentiment_dist.keys()),
            title="Overall Sentiment Distribution"
        )
        st.plotly_chart(fig, use_container_width=True)

def show_fraud_detection():
    """Display fraud detection interface"""
    
    st.header("🔍 Fraud Detection System")
    
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.subheader("🚨 Transaction Analysis")
        
        # Transaction input
        with st.form("transaction_form"):
            st.write("**Transaction Details:**")
            
            amount = st.number_input("Amount ($)", min_value=0.01, value=150.00)
            merchant = st.text_input("Merchant", value="Amazon")
            category = st.selectbox("Category", ["Online Shopping", "Grocery", "Gas Station", "Restaurant", "ATM", "Other"])
            location = st.text_input("Location", value="New York, NY")
            time = st.time_input("Time", value=datetime.now().time())
            
            submitted = st.form_submit_button("🔍 Analyze Transaction", type="primary")
        
        if submitted:
            with st.spinner("Analyzing transaction for fraud..."):
                import time
                time.sleep(2)
                
                # Mock fraud analysis
                fraud_result = {
                    "is_fraud": amount > 1000 or "suspicious" in merchant.lower(),
                    "fraud_probability": min(0.95, amount / 10000 + 0.1),
                    "risk_level": "high" if amount > 1000 else "medium" if amount > 500 else "low",
                    "risk_factors": [
                        "Large transaction amount" if amount > 1000 else None,
                        "Unusual merchant" if "suspicious" in merchant.lower() else None,
                        "Off-hours transaction" if time.hour < 6 or time.hour > 22 else None
                    ],
                    "anomaly_score": 0.75 if amount > 1000 else 0.35,
                    "confidence": 0.92
                }
                
                # Filter out None values
                fraud_result["risk_factors"] = [f for f in fraud_result["risk_factors"] if f is not None]
                
                # Display results
                st.subheader("🎯 Analysis Results")
                
                # Fraud decision
                if fraud_result["is_fraud"]:
                    st.markdown('<div class="danger-alert">⚠️ <strong>FRAUD DETECTED</strong> - This transaction appears to be fraudulent!</div>', unsafe_allow_html=True)
                else:
                    st.markdown('<div class="success-alert">✅ <strong>TRANSACTION APPROVED</strong> - This transaction appears to be legitimate.</div>', unsafe_allow_html=True)
                
                # Risk metrics
                col_a, col_b, col_c = st.columns(3)
                
                with col_a:
                    st.metric("Fraud Probability", f"{fraud_result['fraud_probability']:.2%}")
                
                with col_b:
                    st.metric("Risk Level", fraud_result["risk_level"].title())
                
                with col_c:
                    st.metric("Confidence", f"{fraud_result['confidence']:.2%}")
                
                # Risk factors
                if fraud_result["risk_factors"]:
                    st.write("**Risk Factors:**")
                    for factor in fraud_result["risk_factors"]:
                        st.write(f"• {factor}")
                
                # Recommendations
                st.write("**Recommendations:**")
                if fraud_result["is_fraud"]:
                    st.write("• Block the transaction immediately")
                    st.write("• Contact the customer for verification")
                    st.write("• Monitor account for additional suspicious activity")
                else:
                    st.write("• Process the transaction normally")
                    st.write("• Continue monitoring account activity")
    
    with col2:
        st.subheader("📊 Fraud Detection Statistics")
        
        # Mock statistics
        fraud_stats = {
            "Total Transactions": 15234,
            "Fraud Detected": 43,
            "False Positives": 5,
            "Fraud Rate": "0.28%",
            "Detection Accuracy": "94.2%"
        }
        
        for stat, value in fraud_stats.items():
            st.metric(stat, value)
        
        # Fraud trend chart
        st.subheader("📈 Fraud Detection Trend")
        
        dates = pd.date_range(start='2024-01-01', periods=30, freq='D')
        fraud_counts = np.random.poisson(1.5, 30)
        
        fig = px.line(
            x=dates,
            y=fraud_counts,
            title="Daily Fraud Detection Count",
            labels={'x': 'Date', 'y': 'Fraud Count'}
        )
        st.plotly_chart(fig, use_container_width=True)
        
        # Risk distribution
        st.subheader("🎯 Risk Level Distribution")
        
        risk_dist = {
            "Low": 85,
            "Medium": 12,
            "High": 2,
            "Critical": 1
        }
        
        fig = px.pie(
            values=list(risk_dist.values()),
            names=list(risk_dist.keys()),
            title="Transaction Risk Distribution"
        )
        st.plotly_chart(fig, use_container_width=True)

def show_predictive_analytics():
    """Display predictive analytics interface"""
    
    st.header("📈 Predictive Business Analytics")
    
    # Forecasting options
    col1, col2 = st.columns([1, 2])
    
    with col1:
        st.subheader("🔮 Forecasting Options")
        
        forecast_type = st.selectbox(
            "Forecast Type",
            ["Revenue Forecast", "Customer Acquisition", "Demand Forecasting", "Churn Prediction"]
        )
        
        forecast_period = st.selectbox(
            "Forecast Period",
            ["7 days", "30 days", "90 days", "1 year"]
        )
        
        include_confidence = st.checkbox("Include Confidence Intervals", value=True)
        
        if st.button("🚀 Generate Forecast", type="primary"):
            with st.spinner("Generating forecast..."):
                import time
                time.sleep(3)
                st.success("✅ Forecast generated successfully!")
    
    with col2:
        st.subheader("📊 Forecast Results")
        
        # Generate sample forecast data
        periods = 30
        dates = pd.date_range(start=datetime.now(), periods=periods, freq='D')
        
        # Mock forecast values
        base_trend = np.linspace(1000, 1200, periods)
        seasonal = 50 * np.sin(np.arange(periods) * 2 * np.pi / 7)  # Weekly seasonality
        noise = np.random.normal(0, 20, periods)
        forecast = base_trend + seasonal + noise
        
        # Confidence intervals
        upper_bound = forecast + 50
        lower_bound = forecast - 50
        
        fig = go.Figure()
        
        # Add forecast line
        fig.add_trace(go.Scatter(
            x=dates,
            y=forecast,
            mode='lines',
            name='Forecast',
            line=dict(color='blue', width=2)
        ))
        
        # Add confidence intervals
        if include_confidence:
            fig.add_trace(go.Scatter(
                x=dates,
                y=upper_bound,
                mode='lines',
                name='Upper Bound',
                line=dict(color='lightblue', dash='dash'),
                showlegend=False
            ))
            
            fig.add_trace(go.Scatter(
                x=dates,
                y=lower_bound,
                mode='lines',
                name='Lower Bound',
                line=dict(color='lightblue', dash='dash'),
                fill='tonexty',
                fillcolor='rgba(173, 216, 230, 0.3)',
                showlegend=False
            ))
        
        fig.update_layout(
            title="Revenue Forecast (Next 30 Days)",
            xaxis_title="Date",
            yaxis_title="Revenue ($)",
            hovermode='x unified'
        )
        
        st.plotly_chart(fig, use_container_width=True)
    
    # Analytics insights
    st.subheader("🧠 Key Insights")
    
    insights = [
        "📈 Revenue is expected to grow by 15% over the next month",
        "🎯 Customer acquisition rate is projected to increase by 8%",
        "📊 Demand for Technology products shows strong upward trend",
        "⚠️ Potential customer churn risk identified in Healthcare segment",
        "🔄 Seasonal patterns suggest peak activity on weekends"
    ]
    
    for insight in insights:
        st.markdown(f"• {insight}")
    
    # Model performance
    st.subheader("🎯 Model Performance")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("Mean Absolute Error", "5.2%")
    
    with col2:
        st.metric("R² Score", "0.92")
    
    with col3:
        st.metric("Prediction Accuracy", "94.1%")

def show_rag_system():
    """Display RAG system interface"""
    
    st.header("🧠 RAG Knowledge Base")
    
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.subheader("📚 Knowledge Base Management")
        
        # Add documents
        st.write("**Add Documents:**")
        uploaded_files = st.file_uploader(
            "Upload documents to knowledge base",
            type=['txt', 'pdf', 'docx', 'csv'],
            accept_multiple_files=True
        )
        
        if uploaded_files:
            for file in uploaded_files:
                st.write(f"• {file.name}")
            
            if st.button("📤 Upload to Knowledge Base"):
                with st.spinner("Processing documents..."):
                    import time
                    time.sleep(2)
                    st.success(f"✅ {len(uploaded_files)} documents added to knowledge base!")
        
        # Query interface
        st.write("**Query Knowledge Base:**")
        query = st.text_input("Enter your question:", placeholder="What are the key financial metrics for Q4?")
        
        if st.button("🔍 Search", type="primary"):
            if query:
                with st.spinner("Searching knowledge base..."):
                    import time
                    time.sleep(1)
                    
                    # Mock search results
                    search_results = [
                        {
                            "content": "Q4 financial metrics show strong performance with revenue growth of 15.2% and profit margins improving to 30%. Customer acquisition increased by 12% quarter-over-quarter.",
                            "source": "Q4_Financial_Report.pdf",
                            "similarity": 0.92
                        },
                        {
                            "content": "Key performance indicators for Q4 include: Total Revenue $375K, Customer Satisfaction 94.2%, Fraud Detection Rate 0.28%, and System Uptime 99.9%.",
                            "source": "KPI_Dashboard.xlsx",
                            "similarity": 0.87
                        },
                        {
                            "content": "Financial analysis reveals strong market position with technology sector leading growth at 18.5%, followed by healthcare at 12.3%.",
                            "source": "Market_Analysis.docx",
                            "similarity": 0.83
                        }
                    ]
                    
                    st.subheader("🎯 Search Results")
                    
                    for i, result in enumerate(search_results, 1):
                        with st.expander(f"Result {i} - {result['source']} (Similarity: {result['similarity']:.2%})"):
                            st.write(result['content'])
    
    with col2:
        st.subheader("📊 Knowledge Base Statistics")
        
        # Statistics
        kb_stats = {
            "Total Documents": 1247,
            "Total Chunks": 8934,
            "Knowledge Areas": 15,
            "Last Updated": "2024-01-15 14:30",
            "Storage Size": "2.3 GB"
        }
        
        for stat, value in kb_stats.items():
            st.metric(stat, value)
        
        # Document types
        st.subheader("📄 Document Types")
        
        doc_types = {
            "PDF": 45,
            "Word Documents": 32,
            "Excel Sheets": 18,
            "Text Files": 28,
            "Web Pages": 12
        }
        
        fig = px.bar(
            x=list(doc_types.keys()),
            y=list(doc_types.values()),
            title="Document Type Distribution"
        )
        st.plotly_chart(fig, use_container_width=True)
        
        # Knowledge areas
        st.subheader("🏷️ Knowledge Areas")
        
        areas = [
            "Financial Analysis", "Risk Management", "Customer Service",
            "Market Research", "Compliance", "Technology", "Operations",
            "Human Resources", "Legal", "Strategy"
        ]
        
        for area in areas:
            st.write(f"• {area}")

def show_model_management():
    """Display model management interface"""
    
    st.header("⚙️ Model Management")
    
    # Model overview
    st.subheader("🤖 Model Overview")
    
    models = [
        {
            "Model": "Sentiment Analysis",
            "Type": "RoBERTa",
            "Accuracy": "94.2%",
            "Last Trained": "2024-01-10",
            "Status": "Active"
        },
        {
            "Model": "Fraud Detection",
            "Type": "Isolation Forest",
            "Accuracy": "96.8%",
            "Last Trained": "2024-01-12",
            "Status": "Active"
        },
        {
            "Model": "Text Classification",
            "Type": "BERT",
            "Accuracy": "91.5%",
            "Last Trained": "2024-01-08",
            "Status": "Training"
        },
        {
            "Model": "Chatbot",
            "Type": "GPT-4",
            "Accuracy": "89.3%",
            "Last Trained": "2024-01-14",
            "Status": "Active"
        }
    ]
    
    df_models = pd.DataFrame(models)
    
    # Color code by status
    def highlight_status(row):
        if row['Status'] == 'Active':
            return ['background-color: #d4edda'] * len(row)
        elif row['Status'] == 'Training':
            return ['background-color: #fff3cd'] * len(row)
        else:
            return ['background-color: #f8d7da'] * len(row)
    
    st.dataframe(
        df_models.style.apply(highlight_status, axis=1),
        use_container_width=True,
        hide_index=True
    )
    
    # Model training
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("🏋️ Model Training")
        
        model_to_train = st.selectbox(
            "Select Model",
            ["Sentiment Analysis", "Fraud Detection", "Text Classification", "Chatbot"]
        )
        
        training_data = st.file_uploader(
            "Upload Training Data",
            type=['csv', 'json', 'xlsx']
        )
        
        training_params = st.expander("Training Parameters")
        with training_params:
            learning_rate = st.slider("Learning Rate", 0.0001, 0.01, 0.001, format="%.4f")
            batch_size = st.selectbox("Batch Size", [16, 32, 64, 128])
            epochs = st.slider("Epochs", 1, 100, 10)
        
        if st.button("🚀 Start Training"):
            with st.spinner("Training model..."):
                import time
                time.sleep(3)
                st.success("✅ Model training completed successfully!")
    
    with col2:
        st.subheader("📊 Model Performance")
        
        # Performance metrics
        metrics = {
            "Accuracy": [94.2, 96.8, 91.5, 89.3],
            "Precision": [93.8, 95.2, 90.1, 88.7],
            "Recall": [92.5, 94.8, 89.8, 87.9],
            "F1-Score": [93.1, 95.0, 89.9, 88.3]
        }
        
        metrics_df = pd.DataFrame(metrics, index=["Sentiment", "Fraud", "Classification", "Chatbot"])
        
        fig = px.bar(
            metrics_df.T,
            title="Model Performance Comparison",
            barmode='group'
        )
        st.plotly_chart(fig, use_container_width=True)
    
    # Fine-tuning
    st.subheader("🎯 Fine-tuning Options")
    
    fine_tuning_options = [
        "Domain-specific fine-tuning for financial terminology",
        "Multi-task learning for improved performance",
        "Continual learning with new data",
        "Hyperparameter optimization",
        "Model compression for faster inference"
    ]
    
    for option in fine_tuning_options:
        st.checkbox(option)
    
    # Model deployment
    st.subheader("🚀 Model Deployment")
    
    deployment_options = st.radio(
        "Deployment Environment",
        ["Development", "Staging", "Production"]
    )
    
    if st.button("Deploy Models"):
        with st.spinner(f"Deploying to {deployment_options}..."):
            import time
            time.sleep(2)
            st.success(f"✅ Models deployed to {deployment_options} successfully!")

if __name__ == "__main__":
    main()
