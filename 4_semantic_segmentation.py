import os
import glob
import pandas as pd
import config
import utils

# ==========================================
# ⚙️ 配置区域
# ==========================================
# 最小片段长度 (米)。
# 如果一段语义变化的长度小于这个值（比如车只是路过了一个只有50米宽的商业区），
# 我们认为这是“噪音”或“路过”，不进行切分，而是合并到前一段。
MIN_SEGMENT_LENGTH = 300


def run_semantic_segmentation():
    print("=== ✂️ 语义二次分段模块启动 (Semantic Re-segmentation) ===")

    # 1. 准备路径
    semantics_dir = os.path.join(config.ROOT_DIR, "data", "semantics")
    output_dir = os.path.join(config.ROOT_DIR, "data", "segmented")
    utils.ensure_dir(output_dir)

    csv_files = glob.glob(os.path.join(semantics_dir, "*.csv"))
    if not csv_files:
        print("❌ 没有找到语义文件！请先运行 3_semantic_extraction.py")
        return

    print(f"📊 找到 {len(csv_files)} 个语义轨迹文件，开始处理...")

    total_segments = 0
    total_files = 0

    for i, file_path in enumerate(csv_files):
        file_name = os.path.basename(file_path)
        if (i + 1) % 200 == 0:
            print(f"Processing {i + 1}/{len(csv_files)}...")

        try:
            df = pd.read_csv(file_path)
            if df.empty: continue

            # --- 核心切分逻辑 ---
            segments = []
            current_segment = []
            current_length = 0

            # 记录上一条边的语义标签
            last_label = None

            for _, row in df.iterrows():
                # 1. 确定当前边的语义标签
                # 优先级策略：Landuse (用地) > Highway (道路等级)
                # 因为用地性质更能代表“隐私场景”
                landuse = str(row.get('poi_landuse', ''))
                highway = str(row.get('highway', ''))

                if landuse == 'nan': landuse = ''
                if highway == 'nan': highway = ''

                # 提取主要语义
                if landuse:
                    # 如果有多个 tag (例如 "residential|commercial")，取第一个
                    current_tag = landuse.split('|')[0]
                else:
                    # 如果没有用地信息，用道路等级兜底
                    current_tag = highway

                edge_len = float(row.get('length', 0))

                # 初始化 last_label
                if last_label is None:
                    last_label = current_tag

                # 2. 判断是否切分
                # 条件 A: 语义发生了变化
                if current_tag != last_label:
                    # 条件 B: 检查当前累积的段是否足够长 (平滑处理)
                    if current_length >= MIN_SEGMENT_LENGTH:
                        # 长度足够 -> 正式切分！保存旧段
                        # 为旧段打上标签 (使用该段的主导语义 last_label)
                        seg_df = pd.DataFrame(current_segment)
                        seg_df['segment_id'] = len(segments)  # 0, 1, 2...
                        seg_df['semantic_label'] = last_label
                        segments.append(seg_df)

                        # 开启新段
                        current_segment = []
                        current_length = 0
                        last_label = current_tag  # 更新标签为新的
                    else:
                        # 长度不够 -> 忽略这次变化，强行合并 (平滑)
                        # 保持 last_label 不变，假装这个异类不存在
                        pass

                # 将当前行加入缓存
                current_segment.append(row)
                current_length += edge_len

            # 3. 循环结束，保存最后一段
            if current_segment:
                seg_df = pd.DataFrame(current_segment)
                seg_df['segment_id'] = len(segments)
                seg_df['semantic_label'] = last_label
                segments.append(seg_df)

            # --- 保存结果 ---
            # 我们将切分后的结果存回一个 CSV，用 segment_id 列来区分
            if segments:
                final_df = pd.concat(segments)
                final_df.to_csv(os.path.join(output_dir, file_name), index=False)
                total_segments += len(segments)
                total_files += 1

        except Exception as e:
            print(f"⚠️ Error processing {file_name}: {e}")

    print("-" * 30)
    print(f"🏁 Done! Processed {total_files} files.")
    print(f"📊 Total semantic segments generated: {total_segments}")
    if total_files > 0:
        print(f"📈 Avg segments per trajectory: {total_segments / total_files:.2f}")
    print(f"💾 Results saved in: {output_dir}")


if __name__ == "__main__":
    run_semantic_segmentation()