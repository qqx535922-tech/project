import os
import glob
import random
import pandas as pd
import osmnx as ox
import pyproj
import matplotlib.pyplot as plt
import ast  # <--- 关键工具：用于解析 "(123, 456)" 这种字符串
import config
import utils


def check_results():
    print("=== 📸 最终成果验收模式 (元组拆包版) ===")

    # 1. 准备路径
    matched_dir = os.path.join(config.ROOT_DIR, "data", "matched")
    matched_files = glob.glob(os.path.join(matched_dir, "*.csv"))

    if not matched_files:
        print("❌ 没找到匹配结果文件！")
        return

    print(f"📊 找到 {len(matched_files)} 个匹配成功的文件。")

    # 指定我们要看的那几个文件
    target_names = ["1000_8.csv", "10071_18.csv", "10012_0.csv", "10001_0.csv"]
    sample_files = []
    for t in target_names:
        p = os.path.join(matched_dir, t)
        if os.path.exists(p):
            sample_files.append(p)

    if not sample_files:
        sample_files = random.sample(matched_files, min(3, len(matched_files)))

    # 2. 加载并投影地图
    print("🌍 Loading and Projecting Map...")
    map_path = os.path.join(config.ROOT_DIR, "data", "beijing_drive_network.graphml")
    graph = ox.load_graphml(map_path)
    graph_proj = ox.project_graph(graph)

    print("✅ 地图加载完毕，准备绘图...")

    for match_file_path in sample_files:
        file_name = os.path.basename(match_file_path)
        print(f"\n🎨 Drawing: {file_name}")

        # --- A. 读取匹配结果 ---
        df_match = pd.read_csv(match_file_path)

        # --- B. 读取原始轨迹 ---
        raw_file_path = os.path.join(config.PROCESSED_DATA_DIR, file_name)
        if not os.path.exists(raw_file_path):
            print(f"⚠️ 找不到原始文件 {raw_file_path}")
            continue

        df_raw = pd.read_csv(raw_file_path, header=None, names=['taxi_id', 'time', 'lng', 'lat'])

        # --- C. 坐标转换 ---
        transformer = pyproj.Transformer.from_crs("EPSG:4326", graph_proj.graph['crs'], always_xy=True)
        traj_x, traj_y = transformer.transform(df_raw['lng'].values, df_raw['lat'].values)

        # --- D. 绘图 ---
        fig, ax = plt.subplots(figsize=(15, 15))

        # 设置显示范围
        min_x, max_x = min(traj_x), max(traj_x)
        min_y, max_y = min(traj_y), max(traj_y)
        margin = 500
        ax.set_xlim(min_x - margin, max_x + margin)
        ax.set_ylim(min_y - margin, max_y + margin)

        # 1. 画背景路网
        print("   Rendering background map...")
        ox.plot_graph(graph_proj, ax=ax, show=False, close=False,
                      edge_color='#999999', edge_alpha=0.3, node_size=0,
                      bbox=(max_y + margin, min_y - margin, max_x + margin, min_x - margin))

        # 2. 画原始轨迹
        ax.scatter(traj_x, traj_y, c='red', s=50, label='Raw GPS', zorder=5, alpha=0.7)

        # 3. 画匹配路径
        print("   Rendering matched path...")
        lines_drawn = 0

        for _, row in df_match.iterrows():
            # 【核心修复】数据清洗与拆包
            raw_val = row['edge_u']  # 这是一个字符串: "(266..., 188...)"

            try:
                # 使用 ast.literal_eval 把字符串变成真正的元组
                # 兼容性处理：如果它已经是数字，这里会报错，跳到 except
                if isinstance(raw_val, str) and '(' in raw_val:
                    edge_tuple = ast.literal_eval(raw_val)  # 变成 (u, v)
                    u = int(edge_tuple[0])
                    v = int(edge_tuple[1])
                else:
                    # 如果万一它是正常的单个ID
                    u = int(float(raw_val))
                    v = int(float(row['edge_v']))
            except Exception as e:
                # print(f"Parse error: {e}")
                continue

            # 检查节点是否存在
            if u in graph_proj.nodes and v in graph_proj.nodes:
                u_x, u_y = graph_proj.nodes[u]['x'], graph_proj.nodes[u]['y']
                v_x, v_y = graph_proj.nodes[v]['x'], graph_proj.nodes[v]['y']

                # 画蓝线
                ax.plot([u_x, v_x], [u_y, v_y], c='blue', linewidth=4, alpha=0.8, zorder=6)
                lines_drawn += 1

        print(f"   ✅ Drawn {lines_drawn} matched segments.")

        # 图例
        from matplotlib.lines import Line2D
        custom_lines = [Line2D([0], [0], color='red', marker='o', linestyle='None'),
                        Line2D([0], [0], color='blue', lw=4)]
        ax.legend(custom_lines, ['Raw GPS', 'Map Matched'])

        plt.title(f"Match Result: {file_name}\n(Lines: {lines_drawn})")

        save_img = os.path.join(config.ROOT_DIR, f"check_{file_name}.png")
        plt.savefig(save_img)
        print(f"💾 Image saved: {save_img}")

        # plt.show()


if __name__ == "__main__":
    check_results()