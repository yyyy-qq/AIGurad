import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, GATConv, SAGEConv
from torch_geometric.data import Data, DataLoader
import numpy as np
from typing import List, Tuple, Dict
import networkx as nx

class GraphSAGEModel(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int, num_layers: int = 2):
        super(GraphSAGEModel, self).__init__()
        
        self.convs = nn.ModuleList()
        self.convs.append(SAGEConv(input_dim, hidden_dim))
        
        for _ in range(num_layers - 2):
            self.convs.append(SAGEConv(hidden_dim, hidden_dim))
        
        self.convs.append(SAGEConv(hidden_dim, output_dim))
        
        self.dropout = nn.Dropout(0.5)
    
    def forward(self, x, edge_index):
        for i, conv in enumerate(self.convs[:-1]):
            x = conv(x, edge_index)
            x = F.relu(x)
            x = self.dropout(x)
        
        x = self.convs[-1](x, edge_index)
        return x

class GATModel(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int, num_heads: int = 4):
        super(GATModel, self).__init__()
        
        self.conv1 = GATConv(input_dim, hidden_dim, heads=num_heads, dropout=0.6)
        self.conv2 = GATConv(hidden_dim * num_heads, output_dim, heads=1, concat=False, dropout=0.6)
        
        self.dropout = nn.Dropout(0.6)
    
    def forward(self, x, edge_index):
        x = self.dropout(x)
        x = F.elu(self.conv1(x, edge_index))
        x = self.dropout(x)
        x = self.conv2(x, edge_index)
        return x

class HeterogeneousGNN(nn.Module):
    def __init__(self, node_types: Dict[str, int], edge_types: List[Tuple[str, str, str]], 
                 hidden_dim: int, output_dim: int):
        super(HeterogeneousGNN, self).__init__()
        
        self.node_types = node_types
        self.edge_types = edge_types
        
        self.node_embeddings = nn.ModuleDict({
            node_type: nn.Linear(node_dim, hidden_dim)
            for node_type, node_dim in node_types.items()
        })
        
        self.edge_convs = nn.ModuleDict({
            f"{src}_{rel}_{dst}": SAGEConv(hidden_dim, hidden_dim)
            for src, rel, dst in edge_types
        })
        
        self.output_layer = nn.Linear(hidden_dim, output_dim)
    
    def forward(self, node_features: Dict[str, torch.Tensor], 
                edge_indices: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        
        node_embeddings = {}
        for node_type, features in node_features.items():
            node_embeddings[node_type] = F.relu(self.node_embeddings[node_type](features))
        
        updated_embeddings = {node_type: [] for node_type in self.node_types}
        
        for src, rel, dst in self.edge_types:
            edge_key = f"{src}_{rel}_{dst}"
            if edge_key in edge_indices:
                edge_index = edge_indices[edge_key]
                
                src_emb = node_embeddings[src]
                updated = self.edge_convs[edge_key](src_emb, edge_index)
                updated_embeddings[dst].append(updated)
        
        final_embeddings = {}
        for node_type in self.node_types:
            if updated_embeddings[node_type]:
                final_embeddings[node_type] = torch.mean(
                    torch.stack(updated_embeddings[node_type]), dim=0
                )
            else:
                final_embeddings[node_type] = node_embeddings[node_type]
        
        outputs = {}
        for node_type, emb in final_embeddings.items():
            outputs[node_type] = self.output_layer(emb)
        
        return outputs

class GraphFraudDetector:
    def __init__(self, model_type: str = 'graphsage', input_dim: int = 64, 
                 hidden_dim: int = 128, output_dim: int = 32):
        
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        if model_type == 'graphsage':
            self.model = GraphSAGEModel(input_dim, hidden_dim, output_dim).to(self.device)
        elif model_type == 'gat':
            self.model = GATModel(input_dim, hidden_dim, output_dim).to(self.device)
        else:
            raise ValueError(f"Unknown model type: {model_type}")
        
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=0.01, weight_decay=5e-4)
        self.model_type = model_type
    
    def networkx_to_pyg(self, G: nx.Graph, node_features: Dict[str, np.ndarray]) -> Data:
        node_mapping = {node: idx for idx, node in enumerate(G.nodes())}
        
        edge_list = [(node_mapping[u], node_mapping[v]) for u, v in G.edges()]
        edge_index = torch.tensor(edge_list, dtype=torch.long).t().contiguous()
        
        feature_list = []
        for node in G.nodes():
            if node in node_features:
                feature_list.append(node_features[node])
            else:
                feature_list.append(np.zeros(len(next(iter(node_features.values())))))
        
        x = torch.tensor(np.array(feature_list), dtype=torch.float)
        
        data = Data(x=x, edge_index=edge_index)
        return data
    
    def train(self, train_data: Data, train_mask: torch.Tensor, 
              train_labels: torch.Tensor, epochs: int = 200):
        
        train_data = train_data.to(self.device)
        train_mask = train_mask.to(self.device)
        train_labels = train_labels.to(self.device)
        
        self.model.train()
        
        for epoch in range(epochs):
            self.optimizer.zero_grad()
            
            out = self.model(train_data.x, train_data.edge_index)
            
            loss = F.cross_entropy(out[train_mask], train_labels[train_mask])
            loss.backward()
            self.optimizer.step()
            
            if epoch % 20 == 0:
                train_acc = self.evaluate(train_data, train_mask, train_labels)
    
    def evaluate(self, data: Data, mask: torch.Tensor, labels: torch.Tensor) -> float:
        self.model.eval()
        
        data = data.to(self.device)
        mask = mask.to(self.device)
        labels = labels.to(self.device)
        
        with torch.no_grad():
            out = self.model(data.x, data.edge_index)
            pred = out.argmax(dim=1)
            correct = (pred[mask] == labels[mask]).sum()
            acc = int(correct) / int(mask.sum())
        
        return acc
    
    def get_node_embeddings(self, data: Data) -> np.ndarray:
        self.model.eval()
        
        data = data.to(self.device)
        
        with torch.no_grad():
            embeddings = self.model(data.x, data.edge_index)
        
        return embeddings.cpu().numpy()
    
    def predict(self, data: Data) -> Tuple[np.ndarray, np.ndarray]:
        self.model.eval()
        
        data = data.to(self.device)
        
        with torch.no_grad():
            out = self.model(data.x, data.edge_index)
            probs = F.softmax(out, dim=1)
            pred = out.argmax(dim=1)
        
        return pred.cpu().numpy(), probs.cpu().numpy()
    
    def save(self, path: str):
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'model_type': self.model_type
        }, path)
    
    def load(self, path: str):
        checkpoint = torch.load(path)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.model_type = checkpoint['model_type']

class GraphEmbeddingExtractor:
    def __init__(self, graph_detector: GraphFraudDetector):
        self.detector = graph_detector
    
    def extract_embeddings_for_features(self, G: nx.Graph, 
                                       node_features: Dict[str, np.ndarray],
                                       target_nodes: List[str]) -> np.ndarray:
        
        pyg_data = self.detector.networkx_to_pyg(G, node_features)
        all_embeddings = self.detector.get_node_embeddings(pyg_data)
        
        node_mapping = {node: idx for idx, node in enumerate(G.nodes())}
        target_indices = [node_mapping[node] for node in target_nodes if node in node_mapping]
        
        target_embeddings = all_embeddings[target_indices]
        
        return target_embeddings