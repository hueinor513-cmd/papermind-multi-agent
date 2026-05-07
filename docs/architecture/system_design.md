# PaperMind System Architecture

## 1. 设计理念

PaperMind 采用 **去中心化协作 + 集中式调度** 的混合架构:
- 每个 Agent 具有独立的推理能力和工具集
- Orchestrator 负责全局任务规划和冲突消解
- 共享知识层(Knowledge Graph + Vector DB)作为协作基础

## 2. Agent 通信架构

```
                    ┌──────────────────┐
                    │   Message Bus    │
                    │  (Redis Pub/Sub) │
                    └────────┬─────────┘
                             │
         ┌───────────┬───────┼───────┬───────────┐
         │           │       │       │           │
    ┌────▼───┐ ┌────▼───┐ ┌─▼──┐ ┌─▼────┐ ┌───▼────┐
    │Retrieval│ │Extract │ │Cite│ │Synth │ │Hypothe │
    │ Agent  │ │ Agent  │ │Agt │ │Agent │ │sis Agt │
    └────────┘ └────────┘ └────┘ └──────┘ └────────┘
```

### 消息类型
- `TASK_ASSIGNMENT`: Orchestrator → Agent 任务分配
- `TASK_RESULT`: Agent → Orchestrator 结果返回
- `KNOWLEDGE_SHARE`: Agent ↔ Agent 知识共享
- `CONFLICT_REPORT`: Agent → Orchestrator 矛盾上报
- `CONSENSUS_REQUEST/VOTE`: 多Agent共识投票

## 3. 推理架构: ReAct + Plan-and-Execute

每个Agent采用两层推理:

### 外层: Plan-and-Execute
1. 接收任务 → 分解为子任务DAG
2. 拓扑排序确定执行顺序
3. 按序/并行执行子任务
4. 动态重规划(低置信度时触发)

### 内层: ReAct Loop
每个子任务内部:
```
Think → Act → Observe → Think → Act → Observe → ... → Conclude
```

## 4. 知识图谱层

### 四层结构
| Layer | 节点类型 | 边类型 |
|-------|---------|--------|
| Concept | 概念、理论 | is_a, part_of, related_to |
| Paper | 论文 | cites, cited_by |
| Method | 方法、技术 | implements, improves, applied_to |
| Claim | 论断、发现 | supports, contradicts, extends |

### 跨层边
- Paper → Concept: proposes, uses
- Paper → Method: employs, introduces
- Paper → Claim: asserts, provides_evidence
- Method → Concept: operationalizes

## 5. 因果推理引擎

基于 Pearl's Causal Hierarchy:

```
Level 3: Counterfactual  P(Y_x | X', Y')
    ↑
Level 2: Intervention    P(Y | do(X))
    ↑
Level 1: Association     P(Y | X)
```

核心算法:
- d-Separation 检验: 条件独立性判断
- Backdoor Adjustment: 控制混杂变量
- Frontdoor Adjustment: 通过中介变量估计
- Do-Calculus: 因果效应可辨识性

## 6. 数据流

```
Research Query
     │
     ▼
[Orchestrator] ──── Task DAG Generation
     │
     ├─── [PaperRetrieval] ──→ Paper Collection
     │         │
     ├─── [CitationAnalysis] ──→ Network Metrics
     │         │
     ├─── [KnowledgeExtraction] ──→ Entities + Relations
     │         │
     ├─── [CrossDomainSynthesis] ──→ Unified Knowledge Graph
     │         │
     ├─── [HypothesisGeneration] ──→ Ranked Hypotheses
     │         │
     ├─── [MethodologyAdvisor] ──→ Experimental Design
     │         │
     └─── [WritingAssistant] ──→ Research Report
                │
                ▼
     Final Output: KG + Hypotheses + Methods + Report
```

## 7. 容错机制

- **Agent级**: 低置信度(< 0.3) → 触发重规划
- **系统级**: Agent超时 → 重试/替换Agent
- **数据级**: 矛盾检测 → 共识投票协议
- **全局级**: Pipeline失败 → 优雅降级(输出部分结果)
