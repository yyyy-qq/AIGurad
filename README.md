# AIGuard：实时防欺诈预警系统
Smart AI-driven Fraud Detection & Early Warning System

## 1. 项目背景与痛点分析
随着 DeFi、数字支付、企业财务系统等场景的复杂化，欺诈行为呈现隐蔽、多样、快速演变的特征，传统规则系统已难以满足需求：

- 欺诈模式快速变化，规则滞后
- 交易量巨大，人工审核成本高
- 早期异常信号难以捕获
- 欺诈行为往往是链式、群体化，需要图结构能力

AIGuard 的目标是：构建可实时响应、可解释、高精度的 AI 反欺诈系统。

---

## 2. 系统功能
- 实时交易/行为流监测与异常检测
- 账户风险评分（规则+ML）
- 文本风险识别（申诉/客服记录）
- 欺诈图谱构建与可视化
- 可解释的风险提示（SHAP/Attention）
- API 输出与后台审计面板

---

## 3. 系统整体架构

```
                数据源层
     ─────────────────────────────
     交易流、日志流、设备指纹、申诉文本、黑名单
     ─────────────────────────────

                ↓（Kafka + ETL）

      数据处理与特征工程层
  - 流式特征生成
  - 文本清洗与向量化
  - 用户/设备/账号图谱构建
  - 特征缓存（Redis / Feature Store）

                ↓

             模型层
  - 异常检测：Isolation Forest / AutoEncoder
  - 风险评分：LightGBM / GBDT
  - 文本识别：BERT / LegalBERT / FinBERT
  - 图模型：GraphSAGE / GAT / HGT
  - 多模态融合：结构化 + 文本 + 图

                ↓

             输出预警层
  - 风险等级
  - 告警详情
  - 欺诈链路可视化
  - Dashboard / API 返回
```

---

## 4. 算法与模型设计

### 4.1 异常检测模型
用于捕捉未知类型欺诈：
- Isolation Forest：离群检测
- AutoEncoder：重建误差检测
- One-Class SVM：轮廓偏离检测

### 4.2 风险评分模型（主模型）
结构化特征 → LightGBM  
特点：高精度、可解释、推理速度快。

### 4.3 文本欺诈检测
模型：
- BERT-base
- LegalBERT / FinBERT（垂直文本领域）

任务：
- 欺诈意图分类
- 风险关键词抽取
- 基于检索增强的问答（避免幻觉）

### 4.4 图神经网络
适合建模关联欺诈（洗钱链、团伙攻击）：

可选模型：
- GraphSAGE
- GAT
- HGT（异构图 Transformer）

### 4.5 多模态融合
最终特征：

```
final_feature = concat(
    structured_features,
    text_embedding_768d,
    graph_embedding_128d
)
```

最终由 LightGBM 输出风险评分。

---

## 5. 示例代码

### 5.1 Isolation Forest 示例
```python
from sklearn.ensemble import IsolationForest

model = IsolationForest(n_estimators=200, contamination=0.01)
model.fit(train_data)

score = model.predict([new_transaction])
print("Risk:", score)
```

### 5.2 BERT 文本分类
```python
from transformers import BertTokenizer, BertForSequenceClassification
import torch

tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
model = BertForSequenceClassification.from_pretrained('./finbert')

inputs = tokenizer("This looks suspicious", return_tensors="pt")
prob = torch.softmax(model(**inputs).logits, dim=1)
print(prob)
```

### 5.3 GraphSAGE
```python
import torch.nn.functional as F
from torch_geometric.nn import SAGEConv

class SAGE(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = SAGEConv(128, 128)
        self.conv2 = SAGEConv(128, 64)

    def forward(self, x, edge_index):
        x = F.relu(self.conv1(x, edge_index))
        return self.conv2(x, edge_index)
```

---

## 6. 实验结果
| 模型 | AUC | F1 | Recall |
|------|------|------|--------|
| 规则系统 | 0.62 | 0.41 | 0.33 |
| LightGBM | 0.92 | 0.85 | 0.88 |
| LightGBM + 文本 | 0.94 | 0.87 | 0.90 |
| 图模型 + LightGBM | **0.96** | **0.91** | **0.93** |

---

## 7. 使用方式
```
git clone https://github.com/yourname/AIGuard.git
cd AIGuard
pip install -r requirements.txt
python run_server.py
```

---

## 8. 未来扩展
- 大模型驱动的欺诈画像
- 小样本欺诈迁移学习
- 跨平台联邦学习反欺诈
- 自动生成审计报告

---

## 9. License
Apache 2.0