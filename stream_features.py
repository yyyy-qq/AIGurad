import pandas as pd
import numpy as np
from typing import Dict, List
import redis
import json
from datetime import datetime, timedelta

class StreamFeatureGenerator:
    def __init__(self, redis_client: redis.Redis):
        self.redis_client = redis_client
    
    def generate_transaction_features(self, transaction_id: str) -> Dict:
        transaction_key = f"transaction:{transaction_id}"
        transaction_data = json.loads(self.redis_client.get(transaction_key))
        
        user_id = transaction_data['user_id']
        amount = transaction_data['amount']
        timestamp = datetime.fromisoformat(transaction_data['timestamp'])
        
        features = {}
        
        features.update(self._get_user_historical_features(user_id))
        features.update(self._get_temporal_features(timestamp))
        features.update(self._get_amount_features(user_id, amount))
        features.update(self._get_receiver_features(transaction_data['receiver_account']))
        features.update(self._get_device_features(user_id))
        
        return features
    
    def _get_user_historical_features(self, user_id: str) -> Dict:
        user_key = f"user:{user_id}:recent_transactions"
        recent_transactions = self.redis_client.lrange(user_key, 0, -1)
        
        amounts = []
        intervals = []
        receivers = []
        
        for txn_id in recent_transactions:
            txn_data = json.loads(self.redis_client.get(f"transaction:{txn_id}"))
            amounts.append(txn_data['amount'])
            receivers.append(txn_data['receiver_account'])
        
        return {
            'avg_transaction_amount': np.mean(amounts) if amounts else 0,
            'std_transaction_amount': np.std(amounts) if amounts else 0,
            'max_transaction_amount': max(amounts) if amounts else 0,
            'transaction_count_24h': len(recent_transactions),
            'unique_receivers_24h': len(set(receivers))
        }
    
    def _get_temporal_features(self, timestamp: datetime) -> Dict:
        hour = timestamp.hour
        day_of_week = timestamp.weekday()
        
        is_night = 1 if hour >= 22 or hour <= 6 else 0
        is_weekend = 1 if day_of_week >= 5 else 0
        
        return {
            'hour_of_day': hour,
            'day_of_week': day_of_week,
            'is_night': is_night,
            'is_weekend': is_weekend
        }
    
    def _get_amount_features(self, user_id: str, amount: float) -> Dict:
        user_key = f"user:{user_id}:recent_transactions"
        recent_transactions = self.redis_client.lrange(user_key, 0, -1)
        
        amounts = []
        for txn_id in recent_transactions:
            txn_data = json.loads(self.redis_client.get(f"transaction:{txn_id}"))
            amounts.append(txn_data['amount'])
        
        if amounts:
            mean_amount = np.mean(amounts)
            std_amount = np.std(amounts)
            z_score = (amount - mean_amount) / std_amount if std_amount > 0 else 0
        else:
            z_score = 0
        
        return {
            'amount': amount,
            'amount_z_score': z_score,
            'amount_log': np.log1p(amount)
        }
    
    def _get_receiver_features(self, receiver_account: str) -> Dict:
        blacklist_key = f"blacklist:account:{receiver_account}"
        is_blacklisted = self.redis_client.exists(blacklist_key)
        
        report_count = 0
        if is_blacklisted:
            blacklist_data = self.redis_client.hgetall(blacklist_key)
            report_count = int(blacklist_data.get(b'report_count', 0))
        
        return {
            'receiver_is_blacklisted': int(is_blacklisted),
            'receiver_report_count': report_count
        }
    
    def _get_device_features(self, user_id: str) -> Dict:
        user_devices_key = f"user:{user_id}:devices"
        device_count = self.redis_client.scard(user_devices_key)
        
        return {
            'user_device_count': device_count
        }

class TextFeatureExtractor:
    def __init__(self):
        self.fraud_keywords = [
            '安全账户', '核查账户', '涉嫌洗钱', '涉嫌犯罪',
            '配合调查', '高额返利', '稳赚不赔', '投资内部消息',
            '刷单', '点赞赚钱', '验证金', '保证金'
        ]
    
    def extract_text_features(self, text: str) -> Dict:
        features = {}
        
        features['text_length'] = len(text)
        features['has_urgent_words'] = int(any(word in text for word in ['马上', '立即', '赶紧', '否则']))
        features['has_secrecy_words'] = int(any(word in text for word in ['不要告诉', '保密', '私下']))
        
        keyword_count = sum(1 for keyword in self.fraud_keywords if keyword in text)
        features['fraud_keyword_count'] = keyword_count
        features['has_fraud_keywords'] = int(keyword_count > 0)
        
        return features