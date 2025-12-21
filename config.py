import os

# =====================
# 1. 路径配置
# =====================
# 请根据您的实际情况修改 ROOT_DIR
# 假设 src 与 data 同级，ROOT_DIR 就是 src 的上一级
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

RAW_DATA_DIR = r"D:\T-DRIVE\taxi_log_2008_by_id"  # 原始数据绝对路径
PROCESSED_DATA_DIR = os.path.join(ROOT_DIR, "data", "processed") # 清洗后保存路径

# =====================
# 2. 空间范围约束 (北京区域)
# =====================
# T-Drive 数据集的常用边界
MIN_LAT, MAX_LAT = 39.4, 41.6
MIN_LNG, MAX_LNG = 115.7, 117.4

# =====================
# 3. 数据清洗阈值
# =====================
MIN_POINTS_PER_TRAJ = 10  # 轨迹点少于10个则丢弃
MAX_SPEED_THRESHOLD = 150 # km/h，超过此速度视为漂移点