"""
Data Processing Service
Handles data ingestion, cleaning, and transformation
"""
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Any, Optional
import json
import logging
from config.settings import settings

logger = logging.getLogger(__name__)

class DataProcessor:
    """Service for processing and transforming financial data"""
    
    def __init__(self):
        self.data_cache = {}
        self.supported_formats = ['csv', 'json', 'xlsx', 'parquet']
    
    async def process_transaction_data(
        self,
        file_path: str,
        file_format: str = 'csv'
    ) -> Dict[str, Any]:
        """Process transaction data from file"""
        
        try:
            # Load data based on format
            if file_format == 'csv':
                df = pd.read_csv(file_path)
            elif file_format == 'json':
                df = pd.read_json(file_path)
            elif file_format == 'xlsx':
                df = pd.read_excel(file_path)
            elif file_format == 'parquet':
                df = pd.read_parquet(file_path)
            else:
                raise ValueError(f"Unsupported format: {file_format}")
            
            # Clean and validate data
            df_clean = self._clean_transaction_data(df)
            
            # Extract insights
            insights = self._extract_transaction_insights(df_clean)
            
            # Cache processed data
            cache_key = f"transactions_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
            self.data_cache[cache_key] = df_clean
            
            return {
                "status": "success",
                "records_processed": len(df_clean),
                "insights": insights,
                "cache_key": cache_key
            }
            
        except Exception as e:
            logger.error(f"Error processing transaction data: {e}")
            return {
                "status": "error",
                "error": str(e)
            }
    
    def _clean_transaction_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """Clean and validate transaction data"""
        
        # Ensure required columns exist
        required_columns = ['amount', 'timestamp', 'merchant', 'category']
        for col in required_columns:
            if col not in df.columns:
                df[col] = None
        
        # Clean amount column
        df['amount'] = pd.to_numeric(df['amount'], errors='coerce')
        
        # Clean timestamp column
        df['timestamp'] = pd.to_datetime(df['timestamp'], errors='coerce')
        
        # Remove rows with invalid data
        df = df.dropna(subset=['amount', 'timestamp'])
        
        # Add derived columns
        df['date'] = df['timestamp'].dt.date
        df['hour'] = df['timestamp'].dt.hour
        df['day_of_week'] = df['timestamp'].dt.dayofweek
        df['month'] = df['timestamp'].dt.month
        df['year'] = df['timestamp'].dt.year
        
        # Categorize amounts
        df['amount_category'] = pd.cut(
            df['amount'],
            bins=[0, 10, 50, 100, 500, 1000, float('inf')],
            labels=['micro', 'small', 'medium', 'large', 'very_large', 'huge']
        )
        
        return df
    
    def _extract_transaction_insights(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Extract insights from transaction data"""
        
        insights = {
            "total_transactions": len(df),
            "total_amount": df['amount'].sum(),
            "average_amount": df['amount'].mean(),
            "median_amount": df['amount'].median(),
            "date_range": {
                "start": df['timestamp'].min().isoformat() if not df.empty else None,
                "end": df['timestamp'].max().isoformat() if not df.empty else None
            },
            "top_merchants": df['merchant'].value_counts().head(10).to_dict(),
            "top_categories": df['category'].value_counts().head(10).to_dict(),
            "hourly_distribution": df['hour'].value_counts().sort_index().to_dict(),
            "daily_totals": df.groupby('date')['amount'].sum().tail(7).to_dict(),
            "monthly_trends": df.groupby('month')['amount'].sum().to_dict(),
        }
        
        # Convert date objects to strings for JSON serialization
        if 'daily_totals' in insights:
            insights['daily_totals'] = {
                str(k): v for k, v in insights['daily_totals'].items()
            }
        
        return insights
    
    async def generate_synthetic_data(
        self,
        num_records: int = 1000,
        start_date: Optional[datetime] = None,
        end_date: Optional[datetime] = None
    ) -> pd.DataFrame:
        """Generate synthetic financial data for testing"""
        
        if start_date is None:
            start_date = datetime.now() - timedelta(days=30)
        if end_date is None:
            end_date = datetime.now()
        
        # Generate random timestamps
        timestamps = pd.date_range(start=start_date, end=end_date, freq='H')
        selected_timestamps = np.random.choice(timestamps, num_records, replace=True)
        
        # Generate synthetic transaction data
        merchants = [
            'Amazon', 'Walmart', 'Target', 'Starbucks', 'McDonald\'s',
            'Shell', 'Exxon', 'Home Depot', 'Costco', 'Apple Store',
            'Netflix', 'Uber', 'Lyft', 'Airbnb', 'PayPal'
        ]
        
        categories = [
            'Online Shopping', 'Grocery', 'Food & Dining', 'Gas Station',
            'Entertainment', 'Transportation', 'Utilities', 'Healthcare',
            'Technology', 'Travel', 'Shopping', 'Services'
        ]
        
        data = []
        for i in range(num_records):
            # Generate realistic transaction amounts
            category = np.random.choice(categories)
            
            if category == 'Grocery':
                amount = np.random.lognormal(mean=4.0, sigma=0.5)
            elif category == 'Gas Station':
                amount = np.random.lognormal(mean=3.5, sigma=0.4)
            elif category == 'Food & Dining':
                amount = np.random.lognormal(mean=3.2, sigma=0.6)
            elif category == 'Online Shopping':
                amount = np.random.lognormal(mean=4.5, sigma=0.8)
            else:
                amount = np.random.lognormal(mean=3.8, sigma=0.6)
            
            # Add some fraudulent transactions
            is_fraud = np.random.random() < 0.02  # 2% fraud rate
            if is_fraud:
                amount *= np.random.uniform(5, 20)  # Inflate amount for fraud
            
            data.append({
                'id': f'txn_{i+1:06d}',
                'user_id': f'user_{np.random.randint(1, 1000):04d}',
                'amount': round(amount, 2),
                'timestamp': selected_timestamps[i],
                'merchant': np.random.choice(merchants),
                'category': category,
                'location': np.random.choice(['New York', 'Los Angeles', 'Chicago', 'Houston', 'Phoenix']),
                'payment_method': np.random.choice(['credit_card', 'debit_card', 'bank_transfer', 'cash']),
                'is_fraud': is_fraud,
                'fraud_score': np.random.random() if is_fraud else np.random.random() * 0.3
            })
        
        df = pd.DataFrame(data)
        
        # Add some realistic patterns
        df.loc[df['timestamp'].dt.hour.isin([2, 3, 4]), 'fraud_score'] += 0.2  # Late night bonus
        df.loc[df['amount'] > 1000, 'fraud_score'] += 0.3  # Large amount bonus
        
        return df
    
    async def process_customer_feedback(
        self,
        feedback_data: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """Process customer feedback data"""
        
        try:
            df = pd.DataFrame(feedback_data)
            
            # Clean text data
            if 'text' in df.columns:
                df['text'] = df['text'].astype(str).str.strip()
                df['text_length'] = df['text'].str.len()
                df['word_count'] = df['text'].str.split().str.len()
            
            # Extract basic insights
            insights = {
                "total_feedback": len(df),
                "average_text_length": df['text_length'].mean() if 'text_length' in df.columns else 0,
                "average_word_count": df['word_count'].mean() if 'word_count' in df.columns else 0,
                "feedback_sources": df['source'].value_counts().to_dict() if 'source' in df.columns else {},
                "date_range": {
                    "start": df['timestamp'].min() if 'timestamp' in df.columns else None,
                    "end": df['timestamp'].max() if 'timestamp' in df.columns else None
                }
            }
            
            return {
                "status": "success",
                "insights": insights,
                "processed_data": df.to_dict('records')
            }
            
        except Exception as e:
            logger.error(f"Error processing customer feedback: {e}")
            return {
                "status": "error",
                "error": str(e)
            }
    
    def get_cached_data(self, cache_key: str) -> Optional[pd.DataFrame]:
        """Retrieve cached data"""
        return self.data_cache.get(cache_key)
    
    def clear_cache(self):
        """Clear data cache"""
        self.data_cache.clear()
        logger.info("Data cache cleared")
    
    def get_cache_stats(self) -> Dict[str, Any]:
        """Get cache statistics"""
        return {
            "cache_size": len(self.data_cache),
            "cache_keys": list(self.data_cache.keys()),
            "memory_usage": sum(df.memory_usage(deep=True).sum() for df in self.data_cache.values())
        }
