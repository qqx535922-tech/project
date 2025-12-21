import os
import glob
import math
import pandas as pd
import numpy as np
import config
import utils

# ==========================================
# ⚙️ 参数配置 (根据之前的讨论设定)
# ==========================================
# 权重配置 (总和 1.0)
# 对于出租车数据，"独特性"很重要，但"语义"依然是核心法律依据
W_SEM = 0.6  # 语义权重
W_UNIQUE = 0.4  # 独特性(热度)权重

# 语义分值定义 (Level 1 - Level 5)
SEMANTIC_SCORES = {
    'hospital': 1.0,
    'clinic': 1.0,
    'school': 0.8,
    'university': 0.8,
    'residential': 0.8,
    'living_street': 0.8,

    'commercial': 0.5,
    'retail': 0.5,
    'office': 0.5,

    # ⬇️⬇️⬇️ 核心修改点 ⬇️⬇️⬇️
    'secondary': 0.2,  # 原来是 0.4 -> 降为 0.2
    'tertiary': 0.2,  # 原来是 0.4 -> 降为 0.2 (作为公共道路)
    'unclassified': 0.1,  # 许多不知名小路其实也是通行的
    'default': 0.1,  # 原来是 0.3 -> 降为 0.1 (默认从宽)

    'primary': 0.1,  # 原来是 0.2 -> 降为 0.1
    'motorway': 0.0,
    'trunk': 0.0,
}


def get_semantic_score(row):
    """
    维度一：固有语义敏感度 (S_sem)
    """
    # 1. 获取字段 (转为字符串并小写)
    amenity = str(row.get('poi_amenity', '')).lower()
    landuse = str(row.get('poi_landuse', '')).lower()
    highway = str(row.get('highway', '')).lower()

    # 2. 匹配逻辑 (优先级: Amenity > Landuse > Highway)
    # 只要命中任何一个高敏关键词，就直接返回高分

    # --- Level 1: 极高 (1.0) ---
    if 'hospital' in amenity or 'clinic' in amenity: return 1.0

    # --- Level 2: 高 (0.8) ---
    if 'school' in amenity or 'university' in amenity or 'kindergarten' in amenity: return 0.8
    if 'residential' in landuse: return 0.8
    if highway in ['living_street', 'service']: return 0.8

    # --- Level 3: 中 (0.5) ---
    if 'commercial' in landuse or 'retail' in landuse: return 0.5
    if 'office' in amenity: return 0.5

    # --- Level 4: 低 (0.2 - 0.4) ---
    if highway in ['secondary', 'tertiary']: return 0.4
    if highway in ['primary']: return 0.2

    # --- Level 5: 无 (0.0) ---
    if highway in ['motorway', 'trunk', 'motorway_link', 'trunk_link']: return 0.0

    return SEMANTIC_SCORES['default']


def run_sensitivity_calculation():
    print("=== 🧮 敏感度评估模块启动 (Global Heatmap + Semantic) ===")

    input_dir = os.path.join(config.ROOT_DIR, "data", "segmented")
    output_dir = os.path.join(config.ROOT_DIR, "data", "sensitivity_results")
    utils.ensure_dir(output_dir)

    csv_files = glob.glob(os.path.join(input_dir, "*.csv"))
    if not csv_files:
        print("❌ 未找到分段轨迹文件，请先运行 4_semantic_segmentation.py")
        return

    # ---------------------------------------------------------
    # 🟢 第一阶段：全局热度统计 (Global Heatmap Construction)
    # ---------------------------------------------------------
    print("🔄 Phase 1: Building Global Heatmap (统计路段访问热度)...")

    global_edge_counts = {}

    for i, fpath in enumerate(csv_files):
        if (i + 1) % 500 == 0: print(f"   Scanning file {i + 1}/{len(csv_files)}...")

        try:
            df = pd.read_csv(fpath)
            if df.empty: continue

            # 我们使用 (u, v) 作为路段的唯一标识
            # 统计每一行(每一个路段点)的出现次数
            for _, row in df.iterrows():
                u = str(row['edge_u'])
                v = str(row['edge_v'])
                edge_key = f"{u}_{v}"

                if edge_key not in global_edge_counts:
                    global_edge_counts[edge_key] = 0
                global_edge_counts[edge_key] += 1

        except Exception as e:
            print(f"⚠️ Error reading {os.path.basename(fpath)}: {e}")

    # 计算统计指标 (用于归一化)
    if not global_edge_counts:
        print("❌ 错误：未能统计到任何路段数据！")
        return

    max_count = max(global_edge_counts.values())
    print(f"✅ Heatmap built! Max visits for a single edge: {max_count}")
    print(f"   Total unique edges covered: {len(global_edge_counts)}")

    # ---------------------------------------------------------
    # 🔵 第二阶段：计算敏感度并保存 (Sensitivity Calculation)
    # ---------------------------------------------------------
    print("🔄 Phase 2: Calculating Sensitivity Scores...")

    processed_count = 0

    for i, fpath in enumerate(csv_files):
        fname = os.path.basename(fpath)
        if (i + 1) % 200 == 0: print(f"   Calculating {i + 1}/{len(csv_files)}...")

        try:
            df = pd.read_csv(fpath)
            if df.empty: continue

            sensitivity_list = []

            for _, row in df.iterrows():
                # --- 1. 计算 S_sem (语义分) ---
                s_sem = get_semantic_score(row)

                # --- 2. 计算 S_unique (独特性/热度分) ---
                u = str(row['edge_u'])
                v = str(row['edge_v'])
                edge_key = f"{u}_{v}"

                count = global_edge_counts.get(edge_key, 1)  # 默认为1防止除零

                # 公式：S_unique = 1 - (log(count) / log(max))
                # 热门(count大) -> log大 -> S_unique 小 -> 敏感度低
                # 冷门(count小) -> log小 -> S_unique 大 -> 敏感度高
                if max_count > 1:
                    s_unique = 1.0 - (math.log(count) / math.log(max_count))
                else:
                    s_unique = 0.5  # 只有一条数据时的默认值

                # 确保在 [0, 1] 范围内
                s_unique = max(0.0, min(1.0, s_unique))

                # --- 3. 融合计算 S_final ---
                # 采用加权求和，然后由 min(1, ...) 截断
                # 或者：如果是医院(1.0)，无论多热门，都保持高敏感

                weighted_score = (W_SEM * s_sem) + (W_UNIQUE * s_unique)

                # 兜底修正：如果是核心语义(医院/家)，强制拉高，防止被热度拉低太多
                if s_sem >= 0.8:
                    final_score = max(weighted_score, 0.8)  # 至少保住 0.8
                else:
                    final_score = weighted_score

                final_score = round(final_score, 4)  # 保留4位小数

                sensitivity_list.append(final_score)

            # --- 4. 保存结果 ---
            # 将得分作为新的一列添加到 DataFrame
            df['sensitivity_score'] = sensitivity_list

            # 保存到新目录
            df.to_csv(os.path.join(output_dir, fname), index=False)
            processed_count += 1

        except Exception as e:
            print(f"⚠️ Error processing {fname}: {e}")

    print("-" * 30)
    print(f"🏁 Done! Processed {processed_count} files.")
    print(f"💾 Results saved in: {output_dir}")
    print("✨ Next Step: You can now visualize these scores or proceed to Differential Privacy noise injection.")


if __name__ == "__main__":
    run_sensitivity_calculation()