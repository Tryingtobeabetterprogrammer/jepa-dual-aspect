"""
Heterogeneous Behavior Graph Visualizer (Phase 2).
Uses NetworkX and Matplotlib to render all 8 canonical entity types,
security relations, and Zero Trust threat paths.
"""

import os
import matplotlib.pyplot as plt
import networkx as nx


class BehaviorGraphVisualizer:
    # Color mapping for the 8 canonical entity types from the project synopsis
    NODE_TYPE_COLORS = {
        "Process": "#2563eb",    # Royal Blue
        "File": "#16a34a",       # Forest Green
        "Network": "#dc2626",    # Crimson Red
        "Registry": "#d97706",   # Amber / Orange
        "Memory": "#9333ea",     # Purple
        "Mutex": "#0d9488",      # Teal
        "Attribute": "#eab308",  # Gold / Yellow
        "System": "#db2777",     # Rose Pink
    }

    def __init__(self, output_dir: str = "data/processed"):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)

    def _format_label(self, node_id: str) -> str:
        """Formats long file paths or entity names for readable graph plotting."""
        if ":" in node_id:
            parts = node_id.split(":")
            text = ":".join(parts[1:])
        else:
            text = node_id

        if len(text) > 22:
            return text[:9] + "..." + text[-10:]
        return text

    def plot_graph(
        self,
        G: nx.MultiDiGraph,
        save_filename: str = "behavior_graph.png",
        output_path: str = None,
    ) -> str:
        """
        Renders the heterogeneous graph and highlights normal vs suspicious interactions.
        """
        simple_graph = nx.DiGraph()
        for u, v, data in G.edges(data=True):
            if not simple_graph.has_edge(u, v):
                simple_graph.add_edge(u, v, **data)
            elif data.get("is_suspicious", 0) == 1:
                simple_graph[u][v]["is_suspicious"] = 1

        for n, d in G.nodes(data=True):
            simple_graph.add_node(n, **d)

        plt.figure(figsize=(16, 11), facecolor="#f8fafc")
        plt.title(
            "Dual-Aspect Graph-JEPA: Heterogeneous Behavior Graph (8 Canonical Entity Types)",
            fontsize=15,
            fontweight="bold",
            pad=20,
            color="#0f172a",
        )

        pos = nx.spring_layout(simple_graph, k=0.9, seed=42)

        # 1. Draw Nodes grouped by canonical entity type
        for ntype, color in self.NODE_TYPE_COLORS.items():
            nodes_of_type = [
                n for n, d in simple_graph.nodes(data=True)
                if d.get("node_type") == ntype
            ]
            if nodes_of_type:
                nx.draw_networkx_nodes(
                    simple_graph,
                    pos,
                    nodelist=nodes_of_type,
                    node_color=color,
                    node_size=1100,
                    alpha=0.92,
                    edgecolors="#ffffff",
                    linewidths=2.0,
                    label=f"{ntype} ({len(nodes_of_type)})",
                )

        # 2. Draw Edges (Normal vs Suspicious)
        normal_edges = [
            (u, v) for u, v, d in simple_graph.edges(data=True)
            if d.get("is_suspicious", 0) == 0
        ]
        suspicious_edges = [
            (u, v) for u, v, d in simple_graph.edges(data=True)
            if d.get("is_suspicious", 0) == 1
        ]

        nx.draw_networkx_edges(
            simple_graph,
            pos,
            edgelist=normal_edges,
            edge_color="#94a3b8",
            width=1.5,
            alpha=0.6,
            arrowsize=14,
            arrowstyle="-|>",
            connectionstyle="arc3,rad=0.08",
        )

        if suspicious_edges:
            nx.draw_networkx_edges(
                simple_graph,
                pos,
                edgelist=suspicious_edges,
                edge_color="#dc2626",
                width=2.8,
                alpha=0.95,
                style="dashed",
                arrowsize=18,
                arrowstyle="-|>",
                connectionstyle="arc3,rad=0.15",
            )

        # 3. Draw Node Labels (use bold to avoid DejaVu Sans semibold font warning)
        labels = {n: self._format_label(n) for n in simple_graph.nodes()}
        nx.draw_networkx_labels(
            simple_graph,
            pos,
            labels=labels,
            font_size=8.5,
            font_family="sans-serif",
            font_weight="bold",
            font_color="#0f172a",
        )

        plt.legend(
            title="Canonical Entity Types",
            title_fontsize=10,
            loc="upper left",
            frameon=True,
            facecolor="#ffffff",
            edgecolor="#cbd5e1",
        )

        plt.figtext(
            0.5,
            0.02,
            "Solid Gray Arrows: Normal Interactions | Dashed Red Arrows: Suspicious / Zero-Trust Violations",
            ha="center",
            fontsize=10,
            color="#475569",
            bbox=dict(boxstyle="round,pad=0.5", facecolor="#ffffff", edgecolor="#cbd5e1"),
        )

        plt.axis("off")
        plt.tight_layout()

        final_path = output_path if output_path else os.path.join(self.output_dir, save_filename)
        os.makedirs(os.path.dirname(os.path.abspath(final_path)), exist_ok=True)
        plt.savefig(final_path, dpi=300, bbox_inches="tight")
        plt.close()

        return final_path
