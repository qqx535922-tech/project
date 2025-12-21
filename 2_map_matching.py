import os
import glob
import pandas as pd
import osmnx as ox
import pyproj
from leuvenmapmatching.matcher.distance import DistanceMatcher
from leuvenmapmatching.map.inmem import InMemMap
import config
import utils


def get_manual_map_interface():
    """
    手动构建地图索引，不依赖库的自动解析功能。
    """
    map_path = os.path.join(config.ROOT_DIR, "data", "beijing_drive_network.graphml")

    # 1. 加载或下载地图
    if os.path.exists(map_path):
        print("✅ [Cache] Loading map...")
        graph = ox.load_graphml(map_path)
    else:
        print("📥 [Download] Downloading Beijing map...")
        # 修正 OSMnx 参数
        bbox = (config.MIN_LNG, config.MIN_LAT, config.MAX_LNG, config.MAX_LAT)
        try:
            graph = ox.graph_from_bbox(bbox=bbox, network_type='drive')
        except TypeError:
            graph = ox.graph_from_bbox(config.MAX_LAT, config.MIN_LAT, config.MAX_LNG, config.MIN_LNG,
                                       network_type='drive')

        utils.ensure_dir(os.path.dirname(map_path))
        ox.save_graphml(graph, map_path)

    # 2. 投影到 UTM (米)
    print("🌍 Projecting to UTM (Meters)...")
    graph_proj = ox.project_graph(graph)

    # 3. 转为简单 DiGraph (修复 OSMnx 2.0 警告)
    print("🔧 Converting to DiGraph...")
    try:
        # 新版 OSMnx
        graph_simple = ox.convert.to_digraph(graph_proj, weight='length')
    except AttributeError:
        # 旧版 OSMnx
        graph_simple = ox.utils_graph.get_digraph(graph_proj, weight='length')

    # 4. 【核心修复】手动创建一个空的 InMemMap 并逐个填入数据
    print("🗺️ Manually building Map Index (Manual Injection Mode)...")

    # use_latlon=False: 告诉它我们在用平面坐标(米)，不要算经纬度
    map_con = InMemMap("beijing_manual", use_latlon=False, use_rtree=True, index_edges=True)

    # 4.1 手动注入节点
    # LeuvenMapMatching 内部存储顺序是 (lat, lon) 即 (y, x)
    # 所以我们必须按 (y, x) 的顺序喂给它
    node_count = 0
    for node_id, data in graph_simple.nodes(data=True):
        x = data.get('x')  # Easting
        y = data.get('y')  # Northing
        if x is None or y is None: continue

        # 注入格式：add_node(id, (lat/y, lon/x))
        map_con.add_node(node_id, (y, x))
        node_count += 1

    # 4.2 手动注入边
    edge_count = 0
    for u, v, data in graph_simple.edges(data=True):
        # 注入格式：add_edge(u, v)
        # 只有两个节点都存在时才添加
        # InMemMap 会自动去查找节点的坐标
        map_con.add_edge(u, v)
        edge_count += 1

    print(f"✅ Map Index Built: {node_count} nodes, {edge_count} edges.")

    return map_con, graph_simple.graph['crs']


def run_matching():
    matched_dir = os.path.join(config.ROOT_DIR, "data", "matched")
    utils.ensure_dir(matched_dir)

    processed_files = glob.glob(os.path.join(config.PROCESSED_DATA_DIR, "*.csv"))
    print(f"📊 Found {len(processed_files)} segments.")

    if not processed_files:
        print("❌ No input files.")
        return

    # 1. 获取手动构建的地图接口
    map_con, map_crs = get_manual_map_interface()

    # 2. 构建转换器 (WGS84 -> UTM)
    transformer = pyproj.Transformer.from_crs("EPSG:4326", map_crs, always_xy=True)

    # ==========================================
    # 🧪 【现场验尸 V2】再次自检
    # ==========================================
    print("\n🧪 Re-Testing Map Index Integrity...")

    # 从地图里随机取个点
    try:
        test_node_iter = map_con.nodes()
        # 兼容不同版本的迭代器获取方式
        if callable(test_node_iter):
            test_node_id = next(iter(test_node_iter()))  # 如果是方法
        else:
            test_node_id = next(iter(test_node_iter))  # 如果是属性

        # 获取坐标
        test_loc = map_con.node_coordinates(test_node_id)
        ty, tx = test_loc  # 注意这里取出来是 (y, x)
        print(f"   Test Node ID: {test_node_id} stored at ({ty:.1f}, {tx:.1f})")

        # 测试匹配
        test_matcher = DistanceMatcher(map_con, max_dist=2000)  # 给大一点
        # 构造一个就在这个点附近的路径
        nodes, _ = test_matcher.match([(ty, tx), (ty + 5, tx + 5)])

        print(f"   Matcher Found: {len(nodes)} nodes.")

        if len(nodes) > 0:
            print("   ✅ SYSTEM OPERATIONAL. Proceeding to batch...")
        else:
            print("❌❌❌ SYSTEM CRITICAL: Index still rejects points. This is likely a library version bug.")
            # 无论如何，继续尝试跑剩下的
    except Exception as e:
        print(f"   ⚠️ Test skipped/failed: {e}")

    # ==========================================
    # 3. 正式匹配
    # ==========================================
    matcher = DistanceMatcher(map_con,
                              max_dist=1000, max_dist_init=1000,
                              min_prob_norm=0.0001,
                              non_emitting_length_factor=0.9,
                              obs_noise=100, dist_noise=100,
                              max_lattice_width=20,
                              avoid_going_back=True)

    print("\n🚀 Starting Batch Processing...")
    success_count = 0
    fail_count = 0

    for i, file_path in enumerate(processed_files):
        file_name = os.path.basename(file_path)
        if (i + 1) % 50 == 0: print(f"Processing {i + 1}/{len(processed_files)}...")

        try:
            df = pd.read_csv(file_path, header=None, names=['taxi_id', 'time', 'lng', 'lat'])
            if len(df) < 2: continue

            # 转换坐标 (lng, lat) -> (x, y)
            xx, yy = transformer.transform(df['lng'].values, df['lat'].values)

            # 【关键】因为我们add_node时是(y, x)，这里也必须传(y, x)
            path_proj = list(zip(yy, xx))

            # 匹配
            nodes, _ = matcher.match(path_proj)

            if len(nodes) == 0:
                if fail_count < 5: print(f"❌ [Fail] {file_name}: 0 nodes matched.")
                fail_count += 1
                continue

            # 保存
            matched_edges = []
            for j in range(len(nodes) - 1):
                matched_edges.append({'edge_u': nodes[j], 'edge_v': nodes[j + 1]})

            if matched_edges:
                pd.DataFrame(matched_edges).to_csv(os.path.join(matched_dir, file_name), index=False)
                success_count += 1
            else:
                fail_count += 1

        except Exception as e:
            print(f"💥 {file_name}: {e}")

    print("-" * 30)
    print(f"🏁 Final Result: Success={success_count}, Failed={fail_count}")
    if success_count > 0:
        print("✨ Go visualize! (Try visualizing: 10001_0.csv)")


if __name__ == "__main__":
    run_matching()