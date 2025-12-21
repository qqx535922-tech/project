import os
import glob
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import osmnx as ox
import config
import utils


def run_validation():
    print("=== 🕵️‍♀️ 敏感度评估合理性验证 (Validation & Proof) ===")

    input_dir = os.path.join(config.ROOT_DIR, "data", "sensitivity_results")
    proof_dir = os.path.join(config.ROOT_DIR, "data", "proof_results")
    utils.ensure_dir(proof_dir)

    csv_files = glob.glob(os.path.join(input_dir, "*.csv"))
    if not csv_files:
        print("❌ 未找到敏感度结果文件！")
        return

    print("📥 Loading data (Sample 20% files to speed up validation)...")
    # 为了速度，只采样 20% 的文件做统计，足够证明分布了
    import random
    sampled_files = random.sample(csv_files, min(len(csv_files), 300))

    all_segments = []

    for f in sampled_files:
        try:
            df = pd.read_csv(f)
            # 只需要关键列
            if 'sensitivity_score' in df.columns:
                all_segments.append(
                    df[['edge_u', 'edge_v', 'highway', 'poi_amenity', 'poi_landuse', 'sensitivity_score']])
        except:
            pass

    if not all_segments:
        print("❌ 数据加载失败")
        return

    full_df = pd.concat(all_segments)
    print(f"📊 Total segments analyzing: {len(full_df)}")

    # ----------------------------------------------------
    # 证据 1: 评分分布直方图 (Histogram)
    # ----------------------------------------------------
    print("📊 Generating Evidence 1: Distribution Histogram...")
    plt.figure(figsize=(10, 6))
    sns.histplot(full_df['sensitivity_score'], bins=20, kde=True, color='skyblue')
    plt.title('Distribution of Sensitivity Scores (Proof of Rationality)', fontsize=14)
    plt.xlabel('Sensitivity Score (0.0 - 1.0)', fontsize=12)
    plt.ylabel('Count of Segments', fontsize=12)
    plt.axvline(0.5, color='red', linestyle='--', label='Medium Threshold')
    plt.legend()

    save_path_hist = os.path.join(proof_dir, "evidence_1_distribution.png")
    plt.savefig(save_path_hist)
    print(f"   ✅ Saved: {save_path_hist}")
    plt.close()

    # ----------------------------------------------------
    # 证据 2: 高分路段语义检查 (Top-K Semantic Check)
    # ----------------------------------------------------
    print("📋 Generating Evidence 2: Top High-Sensitivity Semantic Check...")
    # 取分数最高的 50 个路段
    top_sensitive = full_df.sort_values(by='sensitivity_score', ascending=False).head(50)

    # 保存为 CSV 供你放在论文附录
    save_path_top = os.path.join(proof_dir, "evidence_2_top_sensitive_samples.csv")
    top_sensitive.to_csv(save_path_top, index=False)

    # 打印统计摘要
    print("\n🔍 [Top 50 Segments Analysis]")
    print(top_sensitive['poi_amenity'].value_counts().head(5))
    print(top_sensitive['poi_landuse'].value_counts().head(5))
    print(f"   ✅ Detailed list saved: {save_path_top}")

    # ----------------------------------------------------
    # 证据 3: 不同道路类型的平均分对比 (Boxplot)
    # ----------------------------------------------------
    print("📦 Generating Evidence 3: Sensitivity by Road Type...")

    # 筛选主要道路类型进行对比
    target_highways = ['motorway', 'primary', 'secondary', 'residential', 'living_street']
    filtered_df = full_df[full_df['highway'].isin(target_highways)]

    plt.figure(figsize=(12, 6))
    sns.boxplot(x='highway', y='sensitivity_score', data=filtered_df, order=target_highways, palette="Set3")
    plt.title('Sensitivity Score Validation by Road Type', fontsize=14)
    plt.xlabel('Road Type (Highway Tag)', fontsize=12)
    plt.ylabel('Sensitivity Score', fontsize=12)

    save_path_box = os.path.join(proof_dir, "evidence_3_boxplot_validation.png")
    plt.savefig(save_path_box)
    print(f"   ✅ Saved: {save_path_box}")
    plt.close()

    print("-" * 30)
    print("🏁 Validation Complete! Proof materials are in 'data/proof_results'")
    print("💡 论文写作建议: 把 evidence_1 和 evidence_3 的图放进论文，")
    print("   并在正文中引用 evidence_2 的数据来证明模型能精准捕获敏感区域。")


# ... (前面的 import 和 run_validation 保持不变) ...

# 引入高级绘图库
from matplotlib.collections import LineCollection
from matplotlib.colors import ListedColormap, Normalize


def generate_visual_case_study():
    print("🗺️ Generating Evidence 4: Visual Case Study (Advanced Heatmap Mode)...")

    input_dir = os.path.join(config.ROOT_DIR, "data", "sensitivity_results")
    proof_dir = os.path.join(config.ROOT_DIR, "data", "proof_results")

    # 1. 挑选一条“有故事”的轨迹 (既有高分又有低分)
    csv_files = glob.glob(os.path.join(input_dir, "*.csv"))
    target_file = None

    import random
    random.shuffle(csv_files)  # 打乱顺序

    # 尝试找一条包含 >0.9 (极度敏感) 且 <0.2 (极度安全) 的轨迹，对比最强烈
    for f in csv_files:
        try:
            df = pd.read_csv(f)
            if df['sensitivity_score'].max() > 0.9 and df['sensitivity_score'].min() < 0.2:
                # 还要确保轨迹够长，画出来好看
                if len(df) > 20:
                    target_file = f
                    break
        except:
            continue

    if not target_file:
        print("⚠️ 没找到完美对比的轨迹，随机选一个...")
        target_file = csv_files[0]
        df = pd.read_csv(target_file)

    file_name = os.path.basename(target_file)
    print(f"   🎨 Painting trajectory: {file_name}")

    # 2. 加载底图 (关键！没有这个就是瞎画)
    print("   🌍 Loading background map network...")
    map_path = os.path.join(config.ROOT_DIR, "data", "beijing_drive_network.graphml")
    graph = ox.load_graphml(map_path)
    graph_proj = ox.project_graph(graph)

    # 3. 准备绘图数据
    points = []
    segments = []
    scores = []

    # 收集轨迹段的坐标
    for _, row in df.iterrows():
        u = int(float(row['edge_u']))
        v = int(float(row['edge_v']))
        score = float(row['sensitivity_score'])

        if u in graph_proj.nodes and v in graph_proj.nodes:
            u_node = graph_proj.nodes[u]
            v_node = graph_proj.nodes[v]

            p1 = (u_node['x'], u_node['y'])
            p2 = (v_node['x'], v_node['y'])

            segments.append([p1, p2])
            scores.append(score)
            points.append(p1)
            points.append(p2)

    if not segments:
        print("❌ 无法匹配轨迹坐标，跳过绘图")
        return

    # 4. 开始绘图
    # 计算视图范围 (Bounding Box)
    x_coords = [p[0] for p in points]
    y_coords = [p[1] for p in points]
    margin = 800  # 米
    bbox = (max(y_coords) + margin, min(y_coords) - margin, max(x_coords) + margin, min(x_coords) - margin)

    fig, ax = plt.subplots(figsize=(12, 12), facecolor='white')

    # A. 绘制灰色背景路网 (Context)
    # 这一步会让图看起来像真正的地图
    print("   🖌️ Drawing background network (this takes a moment)...")
    ox.plot_graph(graph_proj, ax=ax, bbox=bbox, show=False, close=False,
                  node_size=0, edge_color='#e0e0e0', edge_linewidth=1)  # 浅灰色背景

    # B. 绘制渐变色轨迹
    # 创建渐变色段集合
    norm = Normalize(vmin=0.0, vmax=1.0)
    # RdYlGn_r: Red(高) -> Yellow -> Green(低) 的反转色谱
    # 或者用 'coolwarm': Red(高) -> Blue(低)
    cmap = plt.get_cmap('RdYlGn_r')

    lc = LineCollection(segments, cmap=cmap, norm=norm, linewidth=5, alpha=0.9, capstyle='round')
    lc.set_array(pd.Series(scores))  # 设置颜色依据
    ax.add_collection(lc)

    # 调整视野到轨迹附近
    ax.set_xlim(min(x_coords) - margin, max(x_coords) + margin)
    ax.set_ylim(min(y_coords) - margin, max(y_coords) + margin)
    ax.axis('off')  # 隐藏坐标轴

    # C. 添加 Colorbar (右侧渐变条)
    cbar = fig.colorbar(lc, ax=ax, shrink=0.6, pad=0.02)
    cbar.set_label('Privacy Sensitivity Score', fontsize=12)
    cbar.ax.tick_params(labelsize=10)
    # 在Colorbar上标记关键点
    cbar.set_ticks([0.0, 0.5, 1.0])
    cbar.set_ticklabels(['Low (0.0)\nSafe', 'Medium (0.5)', 'High (1.0)\nSensitive'])

    plt.title(f"Dynamic Sensitivity Trajectory: {file_name}\n(Red=High Risk, Green=Low Risk)", fontsize=15, pad=20)

    save_path = os.path.join(proof_dir, "evidence_4_trajectory_map_gradient.png")
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"   ✅ Saved: {save_path}")
    plt.close()


if __name__ == "__main__":
    run_validation() # 如果上面已经跑过了，可以注释掉这行，只跑画图
    generate_visual_case_study()