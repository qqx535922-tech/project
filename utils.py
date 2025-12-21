import os
import numpy as np  # 必须使用 numpy 而不是 math


def ensure_dir(directory):
    """如果目录不存在，则创建它"""
    if not os.path.exists(directory):
        os.makedirs(directory)
        print(f"Created directory: {directory}")


def haversine_distance(lat1, lon1, lat2, lon2):
    """
    计算两点间的地球表面距离 (单位: km)
    支持向量化计算 (Pandas Series 或 Numpy Array)
    """
    R = 6371.0  # 地球半径 (km)

    # 核心修改：使用 np.radians 而不是 math.radians
    # 这样才能处理 Series 类型的输入
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])

    dlat = lat2 - lat1
    dlon = lon2 - lon1

    # 使用 np.sin, np.cos, np.arctan2
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    c = 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))

    distance = R * c
    return distance


def calculate_speed(dist_km, time_diff_seconds):
    """计算速度 (km/h)"""
    if time_diff_seconds == 0:
        return 0
    return (dist_km / time_diff_seconds) * 3600