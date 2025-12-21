import os
import glob
import pandas as pd
import numpy as np
import config
import utils


def process_and_split_trajectory(file_path):
    """
    读取原始文件，清洗数据，并根据时间间隔将其切分为多个子轨迹
    """
    try:
        # 1. 基础读取与清洗
        df = pd.read_csv(file_path, header=None, names=['taxi_id', 'time', 'lng', 'lat'], on_bad_lines='skip')
        df['lng'] = pd.to_numeric(df['lng'], errors='coerce')
        df['lat'] = pd.to_numeric(df['lat'], errors='coerce')
        df = df.dropna(subset=['lng', 'lat', 'time'])
        df['time'] = pd.to_datetime(df['time'])
        df = df.sort_values(by='time').drop_duplicates(subset=['time'])

        # 空间过滤 (北京范围)
        df = df[
            (df['lat'] >= config.MIN_LAT) & (df['lat'] <= config.MAX_LAT) &
            (df['lng'] >= config.MIN_LNG) & (df['lng'] <= config.MAX_LNG)
            ]

        if len(df) < 5: return []

        # 2. 计算速度和时间差
        df['time_diff'] = df['time'].diff().dt.total_seconds().fillna(0)

        prev_lat = df['lat'].shift(1)
        prev_lng = df['lng'].shift(1)
        df['dist_diff'] = utils.haversine_distance(
            df['lat'], df['lng'],
            prev_lat.fillna(df['lat']), prev_lng.fillna(df['lng'])
        )

        # 计算速度 (km/h)
        # time_diff 可能是 0，处理一下
        safe_time_diff = df['time_diff'].replace(0, np.nan) / 3600.0
        df['speed'] = df['dist_diff'] / safe_time_diff

        # 3. 标记切分点 (Split Points)
        # 条件 A: 时间间隔 > 5分钟 (300秒) -> 视为断裂/停车
        # 条件 B: 距离间隔 > 2公里 -> 视为信号丢失/飞线
        # cumsum() 会生成段ID: 0, 0, 0, 1, 1, 2, 2, 2...
        df['segment_id'] = ((df['time_diff'] > 300) | (df['dist_diff'] > 2.0)).cumsum()

        valid_segments = []

        # 4. 遍历每一段进行单独清洗
        for seg_id, seg_df in df.groupby('segment_id'):
            # (A) 长度检查: 如果这一段只有不到 5 个点，丢弃
            if len(seg_df) < 5: continue

            # (B) 位移检查: 如果这一段总位移 < 0.5km，视为原地打转，丢弃
            start_lat, start_lng = seg_df.iloc[0]['lat'], seg_df.iloc[0]['lng']
            end_lat, end_lng = seg_df.iloc[-1]['lat'], seg_df.iloc[-1]['lng']
            od_dist = utils.haversine_distance(start_lat, start_lng, end_lat, end_lng)
            if od_dist < 0.5: continue

            # (C) 速度过滤 (保留 5~150 km/h)
            # 注意：这里我们只保留合理的点，但不再次切分，以免切得太碎
            # 也可以选择只保留 valid_speed 的点
            valid_speed_mask = (seg_df['speed'] > 5) & (seg_df['speed'] < 150)
            valid_speed_mask.iloc[0] = True  # 总是保留起点

            clean_seg = seg_df[valid_speed_mask].copy()

            if len(clean_seg) >= 10:  # 最终检查点数
                valid_segments.append(clean_seg)

        return valid_segments

    except Exception as e:
        print(f"Error processing {file_path}: {e}")
        return []


def run():
    # 1. 清理目录
    utils.ensure_dir(config.PROCESSED_DATA_DIR)

    all_files = glob.glob(os.path.join(config.RAW_DATA_DIR, "*.txt"))
    # 处理前 200 个文件
    test_files = all_files[:200]
    print(f"Processing {len(test_files)} files with SEGMENTATION strategy...")

    total_segments = 0
    for i, file_path in enumerate(test_files):
        file_name = os.path.basename(file_path).replace(".txt", "")

        # 获取切分后的片段列表
        segments = process_and_split_trajectory(file_path)

        for idx, seg_df in enumerate(segments):
            # 保存为: 原文件名_片段序号.csv (例如 1000_0.csv, 1000_1.csv)
            save_name = f"{file_name}_{idx}.csv"
            save_path = os.path.join(config.PROCESSED_DATA_DIR, save_name)

            # 只保存需要的列
            seg_df[['taxi_id', 'time', 'lng', 'lat']].to_csv(save_path, index=False, header=False)
            total_segments += 1

        if (i + 1) % 50 == 0:
            print(f"Processed {i + 1} files, generated {total_segments} valid segments...")

    print(f"Done. Generated {total_segments} clean trajectory segments.")


if __name__ == "__main__":
    run()