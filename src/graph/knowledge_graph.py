"""
Dynamic Knowledge Graph Engine.

Implements a multi-layer graph combining:
- Concept Layer: Scientific concepts and their hierarchies
- Paper Layer: Papers and citation relationships
- Method Layer: Methodologies and their applications
- Claim Layer: Research claims and evidence networks

Supports both in-memory (NetworkX) and persistent (Neo4j) backends.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from typing import Any, Optional

import networkx as nx
import numpy as np


@dataclass
class GraphNode:
    """A node in the knowledge graph."""
    node_id: str = field(default_factory=lambda: str(uuid.uuid4())[:12])
    node_type: str = "concept"  # concept, paper, method, claim, entity
    label: str = ""
    properties: dict[str, Any] = field(default_factory=dict)
    embedding: Optional[np.ndarray] = None
    layer: str = "concept"  # concept, paper, method, claim


@dataclass
class GraphEdge:
    """An edge in the knowledge graph."""
    source_id: str = ""
    target_id: str = ""
    edge_type: str = "related_to"
    weight: float = 1.0
    properties: dict[str, Any] = field(default_factory=dict)
    evidence: list[str] = field(default_factory=list)  # Supporting paper IDs


class KnowledgeGraph:
    """
    Multi-layer knowledge graph with semantic search and reasoning capabilities.

    Architecture:
    - 4 interconnected layers (concept, paper, method, claim)
    - Cross-layer edges for knowledge integration
    - Vector index for semantic similarity queries
    - Subgraph extraction for focused analysis
    - Path-based reasoning (shortest path, all paths, weighted paths)
    """

    def __init__(self, backend: str = "memory"):
        self.backend = backend
        self.graph = nx.MultiDiGraph()
        self._node_index: dict[str, GraphNode] = {}
        self._type_index: dict[str, list[str]] = {}
        self._embedding_index: dict[str, np.ndarray] = {}

    def add_node(self, node: GraphNode) -> str:
        """Add a node to the knowledge graph."""
        self.graph.add_node(
            node.node_id,
            node_type=node.node_type,
            label=node.label,
            layer=node.layer,
            **node.properties,
        )
        self._node_index[node.node_id] = node

        # Update type index
        if node.node_type not in self._type_index:
            self._type_index[node.node_type] = []
        self._type_index[node.node_type].append(node.node_id)

        # Update embedding index
        if node.embedding is not None:
            self._embedding_index[node.node_id] = node.embedding

        return node.node_id

    def add_edge(self, edge: GraphEdge) -> None:
        """Add an edge between two nodes."""
        self.graph.add_edge(
            edge.source_id,
            edge.target_id,
            edge_type=edge.edge_type,
            weight=edge.weight,
            evidence=edge.evidence,
            **edge.properties,
        )

    def get_node(self, node_id: str) -> Optional[GraphNode]:
        """Retrieve a node by ID."""
        return self._node_index.get(node_id)

    def get_neighbors(
        self,
        node_id: str,
        edge_type: Optional[str] = None,
        direction: str = "both",
        max_depth: int = 1,
    ) -> list[GraphNode]:
        """Get neighboring nodes with optional filtering."""
        if node_id not in self.graph:
            return []

        neighbors = set()

        if direction in ("out", "both"):
            for _, target, data in self.graph.out_edges(node_id, data=True):
                if edge_type is None or data.get("edge_type") == edge_type:
                    neighbors.add(target)

        if direction in ("in", "both"):
            for source, _, data in self.graph.in_edges(node_id, data=True):
                if edge_type is None or data.get("edge_type") == edge_type:
                    neighbors.add(source)

        # Multi-hop expansion
        if max_depth > 1:
            for neighbor in list(neighbors):
                deeper = self.get_neighbors(neighbor, edge_type, direction, max_depth - 1)
                neighbors.update(n.node_id for n in deeper)

        return [self._node_index[n] for n in neighbors if n in self._node_index]

    def find_paths(
        self,
        source_id: str,
        target_id: str,
        max_length: int = 5,
    ) -> list[list[str]]:
        """Find all paths between two nodes up to max_length."""
        try:
            paths = list(nx.all_simple_paths(
                self.graph, source_id, target_id, cutoff=max_length
            ))
            return paths
        except (nx.NetworkXError, nx.NodeNotFound):
            return []

    def semantic_search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 10,
        node_type: Optional[str] = None,
    ) -> list[tuple[GraphNode, float]]:
        """Find nodes most similar to query embedding."""
        results = []

        candidates = self._embedding_index
        if node_type:
            type_nodes = set(self._type_index.get(node_type, []))
            candidates = {k: v for k, v in candidates.items() if k in type_nodes}

        for node_id, embedding in candidates.items():
            similarity = float(np.dot(query_embedding, embedding) / (
                np.linalg.norm(query_embedding) * np.linalg.norm(embedding) + 1e-8
            ))
            results.append((self._node_index[node_id], similarity))

        results.sort(key=lambda x: x[1], reverse=True)
        return results[:top_k]

    def detect_communities(self, layer: Optional[str] = None) -> dict[int, list[str]]:
        """Detect communities using Louvain algorithm."""
        subgraph = self.graph
        if layer:
            nodes = [n for n, d in self.graph.nodes(data=True) if d.get("layer") == layer]
            subgraph = self.graph.subgraph(nodes)

        # Convert to undirected for community detection
        undirected = subgraph.to_undirected()
        communities = nx.community.louvain_communities(undirected)
        return {i: list(comm) for i, comm in enumerate(communities)}

    def compute_centrality(self, metric: str = "pagerank") -> dict[str, float]:
        """Compute node centrality scores."""
        if metric == "pagerank":
            return nx.pagerank(self.graph)
        elif metric == "betweenness":
            return nx.betweenness_centrality(self.graph)
        elif metric == "degree":
            return dict(self.graph.degree())
        else:
            return nx.pagerank(self.graph)

    def find_structural_holes(self) -> list[str]:
        """Find nodes that bridge otherwise disconnected communities."""
        betweenness = nx.betweenness_centrality(self.graph)
        threshold = np.percentile(list(betweenness.values()), 90)
        return [node for node, score in betweenness.items() if score >= threshold]

    def extract_subgraph(
        self,
        center_node: str,
        radius: int = 2,
        max_nodes: int = 50,
    ) -> nx.MultiDiGraph:
        """Extract a subgraph around a center node."""
        if center_node not in self.graph:
            return nx.MultiDiGraph()

        nodes = {center_node}
        frontier = {center_node}

        for _ in range(radius):
            next_frontier = set()
            for node in frontier:
                next_frontier.update(self.graph.successors(node))
                next_frontier.update(self.graph.predecessors(node))
            nodes.update(next_frontier)
            frontier = next_frontier

            if len(nodes) >= max_nodes:
                break

        return self.graph.subgraph(list(nodes)[:max_nodes])

    def get_statistics(self) -> dict[str, Any]:
        """Get graph statistics."""
        return {
            "total_nodes": self.graph.number_of_nodes(),
            "total_edges": self.graph.number_of_edges(),
            "node_types": {k: len(v) for k, v in self._type_index.items()},
            "density": nx.density(self.graph),
            "is_connected": nx.is_weakly_connected(self.graph) if self.graph.number_of_nodes() > 0 else False,
            "average_degree": sum(dict(self.graph.degree()).values()) / max(self.graph.number_of_nodes(), 1),
        }

    def export_to_dict(self) -> dict[str, Any]:
        """Export graph to serializable dictionary."""
        return {
            "nodes": [
                {"id": n, **d} for n, d in self.graph.nodes(data=True)
            ],
            "edges": [
                {"source": u, "target": v, **d}
                for u, v, d in self.graph.edges(data=True)
            ],
            "statistics": self.get_statistics(),
        }
