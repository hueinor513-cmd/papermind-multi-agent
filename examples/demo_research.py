"""
Demo: Run a complete multi-agent research session.

This example shows how PaperMind orchestrates 8 specialized agents
to conduct cross-disciplinary research on a given topic.
"""

import asyncio

from src.core.launcher import PaperMindLauncher


async def main():
    """Run a demonstration research session."""

    # Initialize the multi-agent system
    launcher = PaperMindLauncher()
    launcher.initialize()

    # Example 1: Cross-disciplinary research
    print("=" * 70)
    print("Example 1: Cross-Disciplinary Research")
    print("=" * 70)

    result = await launcher.run_research(
        topic="大语言模型在药物分子生成中的应用: 从序列建模到三维构象预测",
        disciplines=["自然语言处理", "计算化学", "药理学", "图神经网络"],
        depth="comprehensive",
        max_papers=80,
        focus_keywords=["molecular generation", "drug discovery", "LLM", "conformer"],
    )

    print("\n--- Research Findings ---")
    print(f"Status: {result.status.value}")
    print(f"Hypotheses Generated: {len(result.hypotheses)}")
    for i, h in enumerate(result.hypotheses[:3], 1):
        print(f"  {i}. {h.get('hypothesis', 'N/A')}")
        print(f"     Confidence: {h.get('confidence', 0):.2f}")
        print(f"     Novelty: {h.get('novelty_score', 0):.2f}")
    print(f"\nMethodology Recommendations: {len(result.methodology_recommendations)}")

    # Example 2: Focused research
    print("\n" + "=" * 70)
    print("Example 2: Focused Cross-Domain Analysis")
    print("=" * 70)

    result2 = await launcher.run_research(
        topic="注意力机制与认知科学中的选择性注意理论的对应关系",
        disciplines=["深度学习", "认知心理学", "神经科学"],
        depth="standard",
    )

    print(f"\nSession Progress:")
    progress = result2.get_progress_summary()
    for key, value in progress.items():
        print(f"  {key}: {value}")


if __name__ == "__main__":
    asyncio.run(main())
