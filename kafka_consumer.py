from kafka import KafkaConsumer
from typing import Dict, List
import json
import redis
from datetime import datetime

class TransactionStreamConsumer:
    def __init__(self, bootstrap_servers: List[str], topics: List[str], redis_client: redis.Redis):
        self.consumer = KafkaConsumer(
            *topics,
            bootstrap_servers=bootstrap_servers,
            value_deserializer=lambda m: json.loads(m.decode('utf-8')),
            auto_offset_reset='latest',
            enable_auto_commit=True,
            group_id='fraud-detection-group'
        )
        self.redis_client = redis_client
        
    def consume_and_process(self):
        for message in self.consumer:
            transaction_data = message.value
            self.process_transaction(transaction_data)
    
    def process_transaction(self, transaction: Dict):
        user_id = transaction['user_id']
        transaction_id = transaction['transaction_id']
        amount = transaction['amount']
        timestamp = transaction['timestamp']
        receiver_account = transaction['receiver_account']
        
        key = f"transaction:{transaction_id}"
        self.redis_client.setex(
            key, 
            3600, 
            json.dumps(transaction)
        )
        
        user_key = f"user:{user_id}:recent_transactions"
        self.redis_client.lpush(user_key, transaction_id)
        self.redis_client.ltrim(user_key, 0, 99)
        
        return transaction_id

class DeviceFingerprintConsumer:
    def __init__(self, bootstrap_servers: List[str], redis_client: redis.Redis):
        self.consumer = KafkaConsumer(
            'device-fingerprint',
            bootstrap_servers=bootstrap_servers,
            value_deserializer=lambda m: json.loads(m.decode('utf-8')),
            auto_offset_reset='latest',
            enable_auto_commit=True
        )
        self.redis_client = redis_client
    
    def consume_fingerprints(self):
        for message in self.consumer:
            fingerprint_data = message.value
            self.store_fingerprint(fingerprint_data)
    
    def store_fingerprint(self, fingerprint: Dict):
        device_id = fingerprint['device_id']
        user_id = fingerprint['user_id']
        
        key = f"device:{device_id}"
        self.redis_client.hmset(key, fingerprint)
        
        user_devices_key = f"user:{user_id}:devices"
        self.redis_client.sadd(user_devices_key, device_id)

class BlacklistConsumer:
    def __init__(self, bootstrap_servers: List[str], redis_client: redis.Redis):
        self.consumer = KafkaConsumer(
            'blacklist-updates',
            bootstrap_servers=bootstrap_servers,
            value_deserializer=lambda m: json.loads(m.decode('utf-8')),
            auto_offset_reset='latest',
            enable_auto_commit=True
        )
        self.redis_client = redis_client
    
    def consume_blacklist_updates(self):
        for message in self.consumer:
            blacklist_data = message.value
            self.update_blacklist(blacklist_data)
    
    def update_blacklist(self, data: Dict):
        account_id = data['account_id']
        reason = data['reason']
        report_count = data.get('report_count', 1)
        
        blacklist_key = f"blacklist:account:{account_id}"
        self.redis_client.hmset(blacklist_key, {
            'reason': reason,
            'report_count': report_count,
            'updated_at': datetime.now().isoformat()
        })
        
        self.redis_client.sadd('blacklist:accounts', account_id)