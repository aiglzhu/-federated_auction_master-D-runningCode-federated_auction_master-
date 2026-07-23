import osmnx as ox


def download_network():

    # 成都范围
    north = 30.80
    south = 30.50
    east = 104.20
    west = 103.90


    # OSMnx 2.x 使用 bbox
    bbox = (
        west,
        south,
        east,
        north
    )


    # 下载道路网络
    G = ox.graph_from_bbox(
        bbox=bbox,
        network_type="drive"
    )


    # 保存
    save_path = (
        r"D:\runningCode\federated_auction_master\dataset"
        r"\Didichuxing\Chengdu\roadnetwork"
        r"\chengdu.graphml"
    )


    ox.save_graphml(
        G,
        save_path
    )


    print("Road network downloaded.")
    print(G)

def count_road_info():
    graph_path = (
        r"D:\runningCode\federated_auction_master"
        r"\dataset\Didichuxing\Chengdu\roadnetwork"
        r"\chengdu.graphml"
    )

    G = ox.load_graphml(graph_path)

    # ===========================
    # 统计节点和边
    # ===========================

    num_nodes = G.number_of_nodes()

    num_edges = G.number_of_edges()

    print("====================")
    print("Chengdu Road Network Statistics")
    print("====================")

    print(
        f"Number of nodes: {num_nodes}"
    )

    print(
        f"Number of edges: {num_edges}"
    )

    print("====================")

if __name__ == "__main__":
    # download_network()
    count_road_info()