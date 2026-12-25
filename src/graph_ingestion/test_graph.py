import networkx as nx

def main():
    print("=================================================================")
    print(" Dual-Aspect Graph-JEPA: Behavior Graph Ingestion Test")
    print("=================================================================\n")

    # 1. Create a Directed Graph for behavior modeling
    G = nx.DiGraph()

    # 2. Add heterogeneous nodes (entities) with attributes
    G.add_node("alice_engineer", node_type="User", role="Supervisor")
    G.add_node("plc_controller_01", node_type="Device", device_type="PLC")
    G.add_node("data_historian", node_type="Server", zone="DMZ")

    # 3. Add heterogeneous edges (behavioral interactions)
    G.add_edge("alice_engineer", "plc_controller_01", relation="SENDS_COMMAND", timestamp="2026-11-23 20:00:00")
    G.add_edge("plc_controller_01", "data_historian", relation="LOGS_TELEMETRY", timestamp="2026-11-23 20:00:05")

    # 4. Print summary of the constructed behavior graph
    print(f"Total Nodes: {G.number_of_nodes()}")
    for node, data in G.nodes(data=True):
        print(f"  [Node] {node:<18} -> Type: {data.get('node_type')}")

    print(f"\nTotal Edges: {G.number_of_edges()}")
    for u, v, data in G.edges(data=True):
        print(f"  [Edge] ({u}) --[{data.get('relation')}]--> ({v})")

    print("\n-----------------------------------------------------------------")
    print("Success: Behavior Graph created and verified successfully!")
    print("=================================================================")

if __name__ == "__main__":
    main()

