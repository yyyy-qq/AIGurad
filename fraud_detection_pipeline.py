import numpy as np
import pandas as pd
from typing import Dict, List, Tuple
import redis
import json
from datetime import datetime

from feature_engineering.stream_features import StreamFeatureGenerator, TextFeatureExtractor
from graph_construction.transaction_graph import TransactionGraphBuilder
from models.anomaly_detection import IsolationForestDetector, AutoEncoderDetector
from models.risk_scoring import LightGBMRiskScorer, EnsembleRiskScorer
from models.text_classifier import BERTFraudClassifier
from models.graph_neural_network import GraphFraudDetector, GraphEmbeddingExtractor

class FraudDetectionPipeline:
    def __init__(self, redis_client: redis.Redis, config: Dict):
        self.redis_client = redis_client
        self.config = config
        
        self.feature_generator = StreamFeatureGenerator(redis_client)
        self.text_extractor = TextFeatureExtractor()
        self.graph_builder = TransactionGraphBuilder(redis_client)
        
        self.isolation_forest = IsolationForestDetector()
        self.isolation_forest.load(config['isolation_forest_path'])
        
        self.autoencoder = AutoEncoderDetector(input_dim=config['input_dim'])
        
        self.risk_scorer = LightGBMRiskScorer()
        self.risk_scorer.load(config['lgb_model_path'])
        
        self.text_classifier = BERTFraudClassifier()
        self.text_classifier.load(config['bert_model_path'])
        
        self.graph_detector = GraphFraudDetector(model_type='graphsage')
        self.graph_detector.load(config['gnn_model_path'])
        self.graph_embedding_extractor = GraphEmbeddingExtractor(self.graph_detector)
    
    def detect_fraud(self, transaction_id: str) -> Dict:
        transaction_key = f"transaction:{transaction_id}"
        transaction_data = json.loads(self.redis_client.get(transaction_key))
        
        structured_features = self.feature_generator.generate_transaction_features(transaction_id)
        
        text_features = {}
        if 'note' in transaction_data and transaction_data['note']:
            text_features = self.text_extractor.extract_text_features(transaction_data['note'])
            text_pred, text_probs = self.text_classifier.predict([transaction_data['note']])
            text_features['text_fraud_prob'] = text_probs[0][1]
        
        graph_features = self._get_graph_features(transaction_data['user_id'])
        
        all_features = {**structured_features, **text_features, **graph_features}
        
        feature_df = pd.DataFrame([all_features])
        
        anomaly_score = self._get_anomaly_score(feature_df)
        
        risk_score = self.risk_scorer.get_risk_score(feature_df)[0]
        
        blacklist_check = self._check_blacklist(transaction_data['receiver_account'])
        
        graph_patterns = self._detect_graph_patterns(transaction_data['user_id'])
        
        final_risk_level, alert_details = self._compute_final_risk(
            risk_score, anomaly_score, blacklist_check, graph_patterns, all_features
        )
        
        result = {
            'transaction_id': transaction_id,
            'risk_score': int(risk_score),
            'risk_level': final_risk_level,
            'anomaly_score': float(anomaly_score),
            'blacklist_hit': blacklist_check['is_blacklisted'],
            'graph_patterns': graph_patterns,
            'alert_details': alert_details,
            'timestamp': datetime.now().isoformat(),
            'features': all_features
        }
        
        self._save_detection_result(result)
        
        return result
    
    def _get_graph_features(self, user_id: str) -> Dict:
        user_key = f"user:{user_id}:recent_transactions"
        recent_txn_ids = self.redis_client.lrange(user_key, 0, 49)
        
        recent_txn_ids = [txn_id.decode('utf-8') for txn_id in recent_txn_ids]
        
        if len(recent_txn_ids) < 5:
            return {
                'graph_in_degree': 0,
                'graph_out_degree': 0,
                'graph_pagerank': 0,
                'graph_clustering': 0
            }
        
        G = self.graph_builder.build_graph_from_transactions(recent_txn_ids)
        graph_features = self.graph_builder.compute_graph_features(user_id)
        
        node_features = {}
        for node in G.nodes():
            if node == user_id:
                basic_features = self.feature_generator.generate_transaction_features(recent_txn_ids[0])
                node_features[node] = np.array([
                    basic_features.get('avg_transaction_amount', 0),
                    basic_features.get('transaction_count_24h', 0),
                    basic_features.get('unique_receivers_24h', 0