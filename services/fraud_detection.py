"""
Fraudulent Transaction Detection Service
Uses machine learning and anomaly detection to identify suspicious transactions
"""
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from typing import Dict, List, Any, Optional, Tuple
from dataclasses import dataclass
from enum import Enum
import json
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix
from config.settings import settings
import logging

logger = logging.getLogger(__name__)

class RiskLevel(Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"

@dataclass
class FraudDetectionResult:
    transaction_id: str
    is_fraud: bool
    fraud_probability: float
    risk_level: RiskLevel
    anomaly_score: float
    risk_factors: List[str]
    recommendations: List[str]
    confidence: float

class FraudDetectionService:
    """Advanced fraud detection using machine learning and rule-based systems"""
    
    def __init__(self):
        self.isolation_forest = IsolationForest(
            contamination=0.1,
            random_state=42
        )
        self.scaler = StandardScaler()
        self.is_trained = False
        self.feature_importance = {}
        self.fraud_patterns = self._load_fraud_patterns()
        self.user_profiles = {}
        
    def _load_fraud_patterns(self) -> Dict[str, Any]:
        """Load known fraud patterns and rules"""
        
        return {
            "velocity_rules": {
                "max_transactions_per_hour": 10,
                "max_transactions_per_day": 50,
                "max_amount_per_hour": 5000.0,
                "max_amount_per_day": 20000.0
            },
            "location_rules": {
                "suspicious_countries": ["XX", "YY", "ZZ"],  # Example country codes
                "max_distance_km": 1000,  # Max distance between consecutive transactions
                "time_threshold_minutes": 30  # Time window for location analysis
            },
            "amount_rules": {
                "large_transaction_threshold": 10000.0,
                "round_number_threshold": 0.8,  # Probability threshold for round numbers
                "micro_transaction_threshold": 1.0
            },
            "merchant_rules": {
                "high_risk_categories": ["gambling", "adult", "crypto"],
                "suspicious_merchants": ["suspicious_merchant_1", "suspicious_merchant_2"]
            },
            "behavioral_rules": {
                "unusual_time_threshold": 0.9,  # Probability threshold for unusual time
                "category_deviation_threshold": 0.7,
                "frequency_anomaly_threshold": 0.8
            }
        }
    
    async def detect_fraud(
        self,
        transaction: Dict[str, Any],
        user_history: Optional[List[Dict[str, Any]]] = None
    ) -> FraudDetectionResult:
        """Main fraud detection method"""
        
        logger.info(f"Analyzing transaction {transaction.get('id', 'unknown')} for fraud")
        
        try:
            # Extract features from transaction
            features = self._extract_features(transaction, user_history)
            
            # Rule-based detection
            rule_results = await self._apply_rules(transaction, user_history)
            
            # Machine learning detection
            ml_results = await self._ml_detection(features)
            
            # Behavioral analysis
            behavioral_results = await self._behavioral_analysis(transaction, user_history)
            
            # Combine results
            final_result = self._combine_results(
                transaction, rule_results, ml_results, behavioral_results
            )
            
            # Update user profile
            self._update_user_profile(transaction, final_result)
            
            return final_result
            
        except Exception as e:
            logger.error(f"Error in fraud detection: {e}")
            return self._error_result(transaction.get('id', 'unknown'), str(e))
    
    def _extract_features(
        self,
        transaction: Dict[str, Any],
        user_history: Optional[List[Dict[str, Any]]] = None
    ) -> Dict[str, float]:
        """Extract numerical features for ML model"""
        
        features = {
            # Transaction features
            "amount": float(transaction.get("amount", 0)),
            "hour_of_day": datetime.fromisoformat(transaction.get("timestamp", datetime.now().isoformat())).hour,
            "day_of_week": datetime.fromisoformat(transaction.get("timestamp", datetime.now().isoformat())).weekday(),
            "is_weekend": float(datetime.fromisoformat(transaction.get("timestamp", datetime.now().isoformat())).weekday() >= 5),
            
            # Amount features
            "log_amount": np.log1p(float(transaction.get("amount", 0))),
            "is_round_number": float(float(transaction.get("amount", 0)) == int(float(transaction.get("amount", 0)))),
            "amount_decimal_places": len(str(float(transaction.get("amount", 0))).split('.')[-1]) if '.' in str(float(transaction.get("amount", 0))) else 0,
            
            # Location features (mock - in real implementation, use actual geolocation)
            "location_risk_score": self._calculate_location_risk(transaction.get("location", "")),
            
            # Merchant features
            "merchant_risk_score": self._calculate_merchant_risk(transaction.get("merchant", "")),
            "merchant_category_risk": self._calculate_category_risk(transaction.get("category", "")),
        }
        
        # Historical features
        if user_history:
            historical_features = self._extract_historical_features(transaction, user_history)
            features.update(historical_features)
        
        return features
    
    def _extract_historical_features(
        self,
        transaction: Dict[str, Any],
        user_history: List[Dict[str, Any]]
    ) -> Dict[str, float]:
        """Extract features based on user transaction history"""
        
        if not user_history:
            return {}
        
        # Convert to DataFrame for easier analysis
        df = pd.DataFrame(user_history)
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        df['amount'] = pd.to_numeric(df['amount'], errors='coerce')
        
        current_time = datetime.fromisoformat(transaction.get("timestamp", datetime.now().isoformat()))
        current_amount = float(transaction.get("amount", 0))
        
        # Calculate historical statistics
        features = {
            "avg_transaction_amount": df['amount'].mean(),
            "std_transaction_amount": df['amount'].std(),
            "median_transaction_amount": df['amount'].median(),
            "max_transaction_amount": df['amount'].max(),
            "min_transaction_amount": df['amount'].min(),
            
            # Amount deviation
            "amount_z_score": (current_amount - df['amount'].mean()) / (df['amount'].std() + 1e-6),
            "amount_percentile": (df['amount'] < current_amount).mean(),
            
            # Velocity features
            "transactions_last_hour": len(df[df['timestamp'] >= current_time - timedelta(hours=1)]),
            "transactions_last_day": len(df[df['timestamp'] >= current_time - timedelta(days=1)]),
            "transactions_last_week": len(df[df['timestamp'] >= current_time - timedelta(weeks=1)]),
            
            "amount_last_hour": df[df['timestamp'] >= current_time - timedelta(hours=1)]['amount'].sum(),
            "amount_last_day": df[df['timestamp'] >= current_time - timedelta(days=1)]['amount'].sum(),
            
            # Time features
            "avg_time_between_transactions": df['timestamp'].diff().dt.total_seconds().mean() / 3600,  # hours
            "time_since_last_transaction": (current_time - df['timestamp'].max()).total_seconds() / 3600,  # hours
            
            # Merchant/category features
            "merchant_frequency": (df['merchant'] == transaction.get("merchant", "")).sum(),
            "category_frequency": (df['category'] == transaction.get("category", "")).sum(),
            "new_merchant": float(transaction.get("merchant", "") not in df['merchant'].values),
            "new_category": float(transaction.get("category", "") not in df['category'].values),
        }
        
        # Handle NaN values
        for key, value in features.items():
            if pd.isna(value):
                features[key] = 0.0
        
        return features
    
    async def _apply_rules(
        self,
        transaction: Dict[str, Any],
        user_history: Optional[List[Dict[str, Any]]] = None
    ) -> Dict[str, Any]:
        """Apply rule-based fraud detection"""
        
        risk_factors = []
        risk_score = 0.0
        
        amount = float(transaction.get("amount", 0))
        timestamp = datetime.fromisoformat(transaction.get("timestamp", datetime.now().isoformat()))
        merchant = transaction.get("merchant", "")
        category = transaction.get("category", "")
        location = transaction.get("location", "")
        
        # Amount-based rules
        if amount > self.fraud_patterns["amount_rules"]["large_transaction_threshold"]:
            risk_factors.append("Large transaction amount")
            risk_score += 0.3
        
        if amount == int(amount) and amount > 100:  # Round number
            risk_factors.append("Round number transaction")
            risk_score += 0.1
        
        # Time-based rules
        if timestamp.hour < 6 or timestamp.hour > 22:  # Unusual hours
            risk_factors.append("Transaction at unusual hours")
            risk_score += 0.2
        
        # Merchant-based rules
        if category in self.fraud_patterns["merchant_rules"]["high_risk_categories"]:
            risk_factors.append("High-risk merchant category")
            risk_score += 0.4
        
        if merchant in self.fraud_patterns["merchant_rules"]["suspicious_merchants"]:
            risk_factors.append("Suspicious merchant")
            risk_score += 0.5
        
        # Velocity rules (if history available)
        if user_history:
            velocity_risk = self._check_velocity_rules(transaction, user_history)
            risk_factors.extend(velocity_risk["factors"])
            risk_score += velocity_risk["score"]
        
        return {
            "risk_score": min(risk_score, 1.0),
            "risk_factors": risk_factors,
            "rule_triggered": len(risk_factors) > 0
        }
    
    def _check_velocity_rules(
        self,
        transaction: Dict[str, Any],
        user_history: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """Check velocity-based fraud rules"""
        
        risk_factors = []
        risk_score = 0.0
        
        current_time = datetime.fromisoformat(transaction.get("timestamp", datetime.now().isoformat()))
        current_amount = float(transaction.get("amount", 0))
        
        # Filter recent transactions
        recent_hour = [t for t in user_history 
                      if datetime.fromisoformat(t["timestamp"]) >= current_time - timedelta(hours=1)]
        recent_day = [t for t in user_history 
                     if datetime.fromisoformat(t["timestamp"]) >= current_time - timedelta(days=1)]
        
        # Check transaction count velocity
        if len(recent_hour) >= self.fraud_patterns["velocity_rules"]["max_transactions_per_hour"]:
            risk_factors.append("High transaction frequency (hour)")
            risk_score += 0.4
        
        if len(recent_day) >= self.fraud_patterns["velocity_rules"]["max_transactions_per_day"]:
            risk_factors.append("High transaction frequency (day)")
            risk_score += 0.3
        
        # Check amount velocity
        hour_amount = sum(float(t["amount"]) for t in recent_hour) + current_amount
        day_amount = sum(float(t["amount"]) for t in recent_day) + current_amount
        
        if hour_amount > self.fraud_patterns["velocity_rules"]["max_amount_per_hour"]:
            risk_factors.append("High transaction amount (hour)")
            risk_score += 0.4
        
        if day_amount > self.fraud_patterns["velocity_rules"]["max_amount_per_day"]:
            risk_factors.append("High transaction amount (day)")
            risk_score += 0.3
        
        return {
            "factors": risk_factors,
            "score": min(risk_score, 1.0)
        }
    
    async def _ml_detection(self, features: Dict[str, float]) -> Dict[str, Any]:
        """Machine learning based fraud detection"""
        
        if not self.is_trained:
            # Use fallback scoring if model not trained
            return self._fallback_ml_scoring(features)
        
        try:
            # Convert features to array
            feature_array = np.array(list(features.values())).reshape(1, -1)
            
            # Scale features
            scaled_features = self.scaler.transform(feature_array)
            
            # Get anomaly score
            anomaly_score = self.isolation_forest.decision_function(scaled_features)[0]
            is_anomaly = self.isolation_forest.predict(scaled_features)[0] == -1
            
            # Convert to probability
            fraud_probability = max(0, (0.5 - anomaly_score) * 2)
            
            return {
                "fraud_probability": fraud_probability,
                "is_anomaly": is_anomaly,
                "anomaly_score": anomaly_score,
                "confidence": 0.8 if self.is_trained else 0.5
            }
            
        except Exception as e:
            logger.error(f"Error in ML detection: {e}")
            return self._fallback_ml_scoring(features)
    
    def _fallback_ml_scoring(self, features: Dict[str, float]) -> Dict[str, Any]:
        """Fallback scoring when ML model is not available"""
        
        # Simple rule-based scoring
        score = 0.0
        
        # High amount transactions
        if features.get("amount", 0) > 5000:
            score += 0.3
        
        # Unusual time
        hour = features.get("hour_of_day", 12)
        if hour < 6 or hour > 22:
            score += 0.2
        
        # Weekend transactions
        if features.get("is_weekend", 0) == 1:
            score += 0.1
        
        # High merchant risk
        if features.get("merchant_risk_score", 0) > 0.5:
            score += 0.3
        
        return {
            "fraud_probability": min(score, 1.0),
            "is_anomaly": score > 0.5,
            "anomaly_score": score,
            "confidence": 0.5
        }
    
    async def _behavioral_analysis(
        self,
        transaction: Dict[str, Any],
        user_history: Optional[List[Dict[str, Any]]] = None
    ) -> Dict[str, Any]:
        """Analyze transaction against user behavioral patterns"""
        
        if not user_history:
            return {"behavioral_score": 0.0, "deviations": []}
        
        deviations = []
        behavioral_score = 0.0
        
        # Analyze spending patterns
        df = pd.DataFrame(user_history)
        df['amount'] = pd.to_numeric(df['amount'], errors='coerce')
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        
        current_amount = float(transaction.get("amount", 0))
        current_time = datetime.fromisoformat(transaction.get("timestamp", datetime.now().isoformat()))
        
        # Amount deviation
        if len(df) > 5:
            avg_amount = df['amount'].mean()
            std_amount = df['amount'].std()
            
            if abs(current_amount - avg_amount) > 3 * std_amount:
                deviations.append("Amount significantly deviates from normal pattern")
                behavioral_score += 0.4
        
        # Time pattern deviation
        df['hour'] = df['timestamp'].dt.hour
        common_hours = df['hour'].mode()
        
        if len(common_hours) > 0 and current_time.hour not in common_hours.values:
            deviations.append("Transaction at unusual time for user")
            behavioral_score += 0.2
        
        # Merchant pattern deviation
        common_merchants = df['merchant'].value_counts().head(5).index.tolist()
        if transaction.get("merchant", "") not in common_merchants:
            deviations.append("New or uncommon merchant for user")
            behavioral_score += 0.1
        
        return {
            "behavioral_score": min(behavioral_score, 1.0),
            "deviations": deviations
        }
    
    def _combine_results(
        self,
        transaction: Dict[str, Any],
        rule_results: Dict[str, Any],
        ml_results: Dict[str, Any],
        behavioral_results: Dict[str, Any]
    ) -> FraudDetectionResult:
        """Combine all detection results into final decision"""
        
        # Weighted combination of scores
        final_score = (
            rule_results["risk_score"] * 0.4 +
            ml_results["fraud_probability"] * 0.4 +
            behavioral_results["behavioral_score"] * 0.2
        )
        
        # Determine fraud decision
        is_fraud = final_score >= settings.fraud_detection_threshold
        
        # Determine risk level
        if final_score >= 0.8:
            risk_level = RiskLevel.CRITICAL
        elif final_score >= 0.6:
            risk_level = RiskLevel.HIGH
        elif final_score >= 0.4:
            risk_level = RiskLevel.MEDIUM
        else:
            risk_level = RiskLevel.LOW
        
        # Combine risk factors
        all_risk_factors = (
            rule_results["risk_factors"] +
            behavioral_results["deviations"]
        )
        
        # Generate recommendations
        recommendations = self._generate_recommendations(risk_level, all_risk_factors)
        
        return FraudDetectionResult(
            transaction_id=transaction.get("id", "unknown"),
            is_fraud=is_fraud,
            fraud_probability=final_score,
            risk_level=risk_level,
            anomaly_score=ml_results["anomaly_score"],
            risk_factors=all_risk_factors,
            recommendations=recommendations,
            confidence=ml_results["confidence"]
        )
    
    def _generate_recommendations(self, risk_level: RiskLevel, risk_factors: List[str]) -> List[str]:
        """Generate recommendations based on risk level and factors"""
        
        recommendations = []
        
        if risk_level == RiskLevel.CRITICAL:
            recommendations.extend([
                "Immediately block the transaction",
                "Contact customer immediately",
                "Freeze account temporarily",
                "Report to fraud investigation team"
            ])
        elif risk_level == RiskLevel.HIGH:
            recommendations.extend([
                "Require additional authentication",
                "Contact customer for verification",
                "Monitor account closely",
                "Consider temporary limits"
            ])
        elif risk_level == RiskLevel.MEDIUM:
            recommendations.extend([
                "Send security alert to customer",
                "Implement additional monitoring",
                "Consider step-up authentication"
            ])
        else:
            recommendations.append("Continue normal processing")
        
        # Add specific recommendations based on risk factors
        if "Large transaction amount" in risk_factors:
            recommendations.append("Verify large amount with customer")
        
        if "High transaction frequency" in risk_factors:
            recommendations.append("Implement velocity controls")
        
        if "New or uncommon merchant" in risk_factors:
            recommendations.append("Verify merchant legitimacy")
        
        return recommendations
    
    def _calculate_location_risk(self, location: str) -> float:
        """Calculate risk score based on location"""
        # Mock implementation - in production, use actual geolocation data
        high_risk_locations = ["country_A", "country_B"]
        if location in high_risk_locations:
            return 0.8
        return 0.2
    
    def _calculate_merchant_risk(self, merchant: str) -> float:
        """Calculate risk score based on merchant"""
        # Mock implementation - in production, use merchant risk database
        high_risk_merchants = ["suspicious_merchant_1", "suspicious_merchant_2"]
        if merchant in high_risk_merchants:
            return 0.9
        return 0.1
    
    def _calculate_category_risk(self, category: str) -> float:
        """Calculate risk score based on category"""
        category_risks = {
            "gambling": 0.8,
            "adult": 0.7,
            "crypto": 0.6,
            "cash_advance": 0.5,
            "money_transfer": 0.4,
            "grocery": 0.1,
            "gas": 0.1,
            "restaurant": 0.1
        }
        return category_risks.get(category.lower(), 0.2)
    
    def _update_user_profile(self, transaction: Dict[str, Any], result: FraudDetectionResult):
        """Update user behavioral profile"""
        user_id = transaction.get("user_id", "unknown")
        
        if user_id not in self.user_profiles:
            self.user_profiles[user_id] = {
                "transaction_count": 0,
                "fraud_alerts": 0,
                "risk_score": 0.0,
                "last_updated": datetime.now()
            }
        
        profile = self.user_profiles[user_id]
        profile["transaction_count"] += 1
        
        if result.is_fraud:
            profile["fraud_alerts"] += 1
        
        # Update risk score (exponential moving average)
        alpha = 0.1
        profile["risk_score"] = (1 - alpha) * profile["risk_score"] + alpha * result.fraud_probability
        profile["last_updated"] = datetime.now()
    
    def _error_result(self, transaction_id: str, error_message: str) -> FraudDetectionResult:
        """Return error result"""
        return FraudDetectionResult(
            transaction_id=transaction_id,
            is_fraud=False,
            fraud_probability=0.0,
            risk_level=RiskLevel.LOW,
            anomaly_score=0.0,
            risk_factors=[f"Error: {error_message}"],
            recommendations=["Review transaction manually"],
            confidence=0.0
        )
    import pandas as pd

    # Load Kaggle credit card fraud dataset
    df = pd.read_csv("creditcard.csv")

    # Convert DataFrame to list of dicts (transaction records)
    transactions = df.drop(columns=["Class"]).to_dict(orient="records")
    labels = df["Class"].astype(bool).tolist()

    # Initialize and train the model
    fraud_detector = FraudDetectionService()
    fraud_detector.train_model(transactions, labels)

    def train_model(self, training_data: List[Dict[str, Any]], labels: List[bool]) -> Dict[str, Any]:
        """Train the fraud detection model"""
        
        try:
            # Extract features from training data
            features_list = []
            for transaction in training_data:
                features = self._extract_features(transaction)
                features_list.append(list(features.values()))
            
            # Convert to numpy array
            X = np.array(features_list)
            
            # Scale features
            X_scaled = self.scaler.fit_transform(X)
            
            # Train isolation forest
            self.isolation_forest.fit(X_scaled)
            self.is_trained = True
            
            # Calculate feature importance (mock)
            feature_names = list(self._extract_features(training_data[0]).keys())
            self.feature_importance = {
                name: np.random.random() for name in feature_names
            }
            
            logger.info("Fraud detection model trained successfully")
            
            return {
                "status": "success",
                "samples_trained": len(training_data),
                "features_count": len(feature_names),
                "contamination": 0.1
            }
            
        except Exception as e:
            logger.error(f"Error training model: {e}")
            return {
                "status": "error",
                "error": str(e)
            }
    
    def get_model_stats(self) -> Dict[str, Any]:
        """Get model statistics and performance metrics"""
        
        return {
            "is_trained": self.is_trained,
            "feature_importance": self.feature_importance,
            "fraud_patterns": self.fraud_patterns,
            "user_profiles_count": len(self.user_profiles),
            "detection_threshold": settings.fraud_detection_threshold,
            "model_type": "Isolation Forest + Rule-based"
        }
