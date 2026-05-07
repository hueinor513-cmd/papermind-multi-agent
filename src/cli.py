"""
Command-line interface for PaperMind.

Usage:
    papermind research "your research topic" --disciplines "NLP,Biology" --depth standard
    papermind status <session_id>
    papermind export <session_id> --format json
"""

from __future__ import annotations

import asyncio
import json
import sys
from typing import Optional

import click

from src.core.launcher import PaperMindLauncher


@click.group()
@click.version_option(version="0.1.0")
def main():
    """PaperMind: Multi-Agent Cross-Disciplinary Research Platform."""
    pass


@main.command()
@click.argument("topic")
@click.option("--disciplines", "-d", default="", help="Comma-separated disciplines")
@click.option("--depth", type=click.Choice(["quick", "standard", "comprehensive", "exhaustive"]), default="standard")
@click.option("--max-papers", default=50, help="Maximum papers to retrieve")
@click.option("--languages", default="en,zh", help="Comma-separated language codes")
@click.option("--config", default=None, help="Path to config file")
@click.option("--output", "-o", default=None, help="Output file path")
def research(
    topic: str,
    disciplines: str,
    depth: str,
    max_papers: int,
    languages: str,
    config: Optional[str],
    output: Optional[str],
):
    """Start a new research session."""
    disc_list = [d.strip() for d in disciplines.split(",") if d.strip()]
    lang_list = [l.strip() for l in languages.split(",") if l.strip()]

    launcher = PaperMindLauncher(config_path=config)
    launcher.initialize()

    result = asyncio.run(launcher.run_research(
        topic=topic,
        disciplines=disc_list,
        depth=depth,
        max_papers=max_papers,
        languages=lang_list,
    ))

    if output:
        with open(output, "w", encoding="utf-8") as f:
            json.dump(result.to_dict(), f, ensure_ascii=False, indent=2)
        click.echo(f"Results saved to: {output}")
    else:
        click.echo(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))


@main.command()
def agents():
    """List all available agents and their capabilities."""
    launcher = PaperMindLauncher()
    launcher.initialize()

    click.echo("\nRegistered Agents:")
    click.echo("=" * 60)
    for agent_id, agent in launcher.agents.items():
        click.echo(f"\n  [{agent_id}]")
        click.echo(f"  Name: {agent.name}")
        click.echo(f"  Description: {agent.description}")
        tools = agent.get_tools()
        click.echo(f"  Tools: {len(tools)}")
        for tool in tools:
            click.echo(f"    - {tool['name']}: {tool['description']}")


@main.command()
def version():
    """Show version information."""
    click.echo("PaperMind v0.1.0")
    click.echo("Multi-Agent Cross-Disciplinary Research Collaboration Platform")
    click.echo("Powered by MiMo LLM")


if __name__ == "__main__":
    main()
