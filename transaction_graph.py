import networkx as nx
from typing import Dict, List, Set
import redis
import json
from collections import defaultdict

class TransactionGraphBuilder:
    def __init__(self, redis_client: redis.Redis):
        self.redis_client = redis_client
        self.graph = nx.DiGraph()
    
    def build_graph_from_transactions(self, transaction_ids: List[str]) -> nx.DiGraph:
        for txn_id in transaction_ids:
            transaction = self._get_transaction(txn_id)
            if transaction:
                self._add_transaction_to_graph(transaction)
        
        return self.graph
    
    def _get_transaction(self, txn_id: str) -> Dict:
        key = f"transaction:{txn_id}"
        data = self.redis_client.get(key)
        return json.loads(data) if data else None
    
    def _add_transaction_to_graph(self, transaction: Dict):
        sender = transaction['user_id']
        receiver = transaction['receiver_account']
        amount = transaction['amount']
        timestamp = transaction['timestamp']
        
        if not self.graph.has_node(sender):
            self.graph.add_node(sender, node_type='user')
        
        if not self.graph.has_node(receiver):
            self.graph.add_node(receiver, node_type='account')
        
        if self.graph.has_edge(sender, receiver):
            self.graph[sender][receiver]['weight'] += amount
            self.graph[sender][receiver]['count'] += 1
        else:
            self.graph.add_edge(
                sender, 
                receiver, 
                weight=amount, 
                count=1,
                first_timestamp=timestamp
            )
    
    def detect_suspicious_patterns(self) -> List[Dict]:
        suspicious_patterns = []
        
        suspicious_patterns.extend(self._detect_fast_circulation())
        suspicious_patterns.extend(self._detect_star_pattern())
        suspicious_patterns.extend(self._detect_layering())
        
        return suspicious_patterns
    
    def _detect_fast_circulation(self) -> List[Dict]:
        patterns = []
        
        for cycle in nx.simple_cycles(self.graph):
            if len(cycle) <= 5:
                total_amount = sum(
                    self.graph[cycle[i]][cycle[(i+1) % len(cycle)]]['weight']
                    for i in range(len(cycle))
                )
                
                patterns.append({
                    'pattern_type': 'fast_circulation',
                    'nodes': cycle,
                    'total_amount': total_amount,
                    'risk_level': 'high'
                })
        
        return patterns
    
    def _detect_star_pattern(self) -> List[Dict]:
        patterns = []
        
        for node in self.graph.nodes():
            in_degree = self.graph.in_degree(node)
            out_degree = self.graph.out_degree(node)
            
            if in_degree > 10 and out_degree == 1:
                out_neighbor = list(self.graph.successors(node))[0]
                total_in_amount = sum(
                    self.graph[pred][node]['weight']
                    for pred in self.graph.predecessors(node)
                )
                
                patterns.append({
                    'pattern_type': 'star_aggregation',
                    'center_node': node,
                    'out_node': out_neighbor,
                    'in_degree': in_degree,
                    'total_amount': total_in_amount,
                    'risk_level': 'high'
                })
        
        return patterns
    
    def _detect_layering(self) -> List[Dict]:
        patterns = []
        
        for node in self.graph.nodes():
            if self.graph.out_degree(node) > 5:
                neighbors = list(self.graph.successors(node))
                
                second_layer = set()
                for neighbor in neighbors:
                    second_layer.update(self.graph.successors(neighbor))
                
                if len(second_layer) > 0:
                    patterns.append({
                        'pattern_type': 'layering',
                        'root_node': node,
                        'first_layer_count': len(neighbors),
                        'second_layer_count': len(second_layer),
                        'risk_level': 'medium'
                    })
        
        return patterns
    
    def compute_graph_features(self, node: str) -> Dict:
        if not self.graph.has_node(node):
            return {}
        
        features = {
            'in_degree': self.graph.in_degree(node),
            'out_degree': self.graph.out_degree(node),
            'total_in_amount': sum(
                self.graph[pred][node]['weight']
                for pred in self.graph.predecessors(node)
            ) if self.graph.in_degree(node) > 0 else 0,
            'total_out_amount': sum(
                self.graph[node][succ]['weight']
                for succ in self.graph.successors(node)
            ) if self.graph.out_degree(node) > 0 else 0
        }
        
        try:
            features['pagerank'] = nx.pagerank(self.graph)[node]
        except:
            features['pagerank'] = 0
        
        try:
            features['clustering_coefficient'] = nx.clustering(self.graph.to_undirected())[node]
        except:
            features['clustering_coefficient'] = 0
        
        return features