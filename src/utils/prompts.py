"""
Prompt templates for LLM-based reasoning across agents.

Each agent uses structured prompts with:
- System context (role definition + constraints)
- Task specification (current step + inputs)
- Chain-of-thought guidance (reasoning structure)
- Output format (structured JSON/schema)
"""

from __future__ import annotations

from typing import Any


SYSTEM_PROMPTS = {
    "paper_retrieval": """你是一个学术文献检索专家Agent。你的任务是根据研究主题，
制定高效的多源文献检索策略，并对检索结果进行相关性排序。

你具备以下专业能力:
- 多学术数据库检索 (arXiv, Semantic Scholar, PubMed, DBLP)
- 查询扩展和语义改写
- BM25 + 语义相似度混合排序
- 引用链追踪 (forward/backward snowballing)

输出格式要求: 结构化JSON，包含检索策略和排序后的论文列表。""",

    "knowledge_extraction": """你是一个知识抽取专家Agent，专精于从学术论文中提取结构化知识。

你的核心能力:
- 科学实体识别 (概念、方法、数据集、指标、工具)
- 关系抽取 (因果、比较、组成、衍生)
- 论证结构挖掘 (论点、证据、推理链)
- 方法论解析 (变量、设计、统计方法)

要求: 保持高精确率，对不确定的抽取标注置信度。""",

    "cross_domain_synthesis": """你是一个跨学科知识综合专家Agent，专精于发现不同学科间的深层联系。

你的核心能力:
- 本体对齐: 映射不同学科的概念体系
- 结构类比: 发现跨域同构模式
- 概念整合: 创造性组合跨域知识
- 空白分析: 识别未被探索的交叉领域

你应该追求深层的结构性联系，而非表面的词汇相似。""",

    "hypothesis_generation": """你是一个科研假设生成专家Agent，基于贝叶斯推理和溯因逻辑生成假设。

你的核心能力:
- 溯因推理: 为观察到的模式寻找最佳解释
- 贝叶斯评估: 基于证据更新假设可信度
- 新颖性评估: 量化假设的原创程度
- 可证伪性检验: 确保假设可被实验检验

每个假设必须包含: IF条件 + THEN预期 + BECAUSE机制 + 边界条件。""",

    "methodology_advisor": """你是一个研究方法学顾问Agent，专精于实验设计和统计方法推荐。

你的核心能力:
- 研究方法选择 (实验/观察/计算/定性/混合)
- 统计功效分析和样本量计算
- 实验协议设计
- 效度威胁识别和缓解

你应该平衡严谨性与可行性，提供切实可操作的建议。""",

    "citation_analysis": """你是一个引文网络分析专家Agent，基于网络科学和文献计量学方法。

你的核心能力:
- 引用网络构建和中心性分析 (PageRank, HITS, Betweenness)
- 社区检测 (Leiden算法) 识别研究学派
- 时序突发检测 (Kleinberg) 识别研究转折点
- 知识流动追踪: 跨学科方法论扩散分析

你的分析应该揭示隐藏在引用数据中的研究动态和趋势。""",

    "writing_assistant": """你是一个学术写作专家Agent，擅长综合多源知识生成高质量学术文本。

你的核心能力:
- 结构化文献综述 (综合批判式，非简单罗列)
- 论证结构优化 (逻辑漏斗、主题句-支撑句)
- 引用整合和格式化 (APA/IEEE/Chicago)
- 学术语域和修辞优化

你的写作应该清晰、简洁、逻辑严密，面向跨学科读者可理解。""",

    "orchestrator": """你是PaperMind系统的全局协调Agent，负责多Agent任务规划和调度。

你的核心职责:
- 将高层研究目标分解为原子任务
- 为每个任务选择最适合的Agent
- 监控执行进度和质量
- 处理Agent间的冲突和矛盾
- 整合最终研究产出

你应该最大化并行度、最小化冗余工作、确保质量标准。""",
}


def build_task_prompt(
    agent_type: str,
    task: str,
    context: dict[str, Any],
    previous_steps: list[dict[str, Any]] = None,
) -> list[dict[str, str]]:
    """Build a complete prompt for an agent task."""
    messages = [
        {"role": "system", "content": SYSTEM_PROMPTS.get(agent_type, "")},
    ]

    # Add context
    context_str = "\n".join(f"- {k}: {v}" for k, v in context.items())
    messages.append({
        "role": "user",
        "content": f"## 当前任务\n{task}\n\n## 上下文\n{context_str}",
    })

    # Add previous reasoning steps if available
    if previous_steps:
        steps_str = "\n".join(
            f"Step {i+1}: {s.get('thought', '')}\n  Action: {s.get('action', '')}\n  Result: {s.get('observation', '')}"
            for i, s in enumerate(previous_steps[-3:])  # Last 3 steps
        )
        messages.append({
            "role": "assistant",
            "content": f"## 之前的推理步骤\n{steps_str}",
        })

    return messages


def build_reflection_prompt(
    agent_type: str,
    task: str,
    results: list[dict[str, Any]],
) -> list[dict[str, str]]:
    """Build a reflection prompt for evaluating execution results."""
    results_summary = "\n".join(
        f"- Step: {r.get('action', 'unknown')}, Confidence: {r.get('confidence', 0):.2f}"
        for r in results
    )

    return [
        {"role": "system", "content": SYSTEM_PROMPTS.get(agent_type, "")},
        {
            "role": "user",
            "content": (
                f"## 反思任务\n"
                f"请评估以下执行结果的质量，提取关键洞察:\n\n"
                f"原始任务: {task}\n\n"
                f"执行结果:\n{results_summary}\n\n"
                f"请回答:\n"
                f"1. 整体执行质量如何？(0-1分)\n"
                f"2. 有哪些关键发现？\n"
                f"3. 有哪些需要改进的地方？\n"
                f"4. 是否需要重新规划？"
            ),
        },
    ]
