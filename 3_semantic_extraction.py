import os
import glob
import ast
import pandas as pd
import geopandas as gpd
import osmnx as ox
import fiona  # <--- 核心修复：引入底层库
from shapely.geometry import LineString, shape
import config
import utils
import warnings

# 忽略警告
warnings.filterwarnings("ignore")

# ==========================================
# ⚙️ 配置区域
# ==========================================
BUFFER_DIST = 50


# ==========================================
# 🛠️ 核心功能函数
# ==========================================

def load_local_shapefiles(graph_crs):
    """
    【防弹修复版】使用 fiona 底层接口读取 Shapefile，
    彻底解决 'module fiona has no attribute path' 的版本冲突问题。
    """
    shp_dir = os.path.join(config.ROOT_DIR, "data", "external", "beijing_shp")

    # 定义文件路径
    path_poi_pts = os.path.join(shp_dir, "gis_osm_pois_free_1.shp")
    path_poi_poly = os.path.join(shp_dir, "gis_osm_pois_a_free_1.shp")
    path_landuse = os.path.join(shp_dir, "gis_osm_landuse_a_free_1.shp")

    gdfs = []

    # 定义裁剪范围 (Left, Bottom, Right, Top)
    # 注意：fiona 的 bbox 顺序通常是 (minx, miny, maxx, maxy)
    bbox_tuple = (config.MIN_LNG, config.MIN_LAT, config.MAX_LNG, config.MAX_LAT)

    print(f"📂 Reading local Shapefiles from: {shp_dir}")
    print(f"   (Filtering BBOX: {bbox_tuple})")

    def safe_read_shp(path, layer_name):
        """内部帮助函数：使用 fiona 安全读取并裁剪"""
        if not os.path.exists(path):
            print(f"   ⚠️ File not found: {os.path.basename(path)}")
            return None

        print(f"   -> Loading {layer_name} (using fiona engine)...")
        try:
            # 【关键修复】直接使用 fiona 打开，绕过 geopandas.read_file
            with fiona.open(path, 'r') as src:
                # 使用 filter 功能进行空间裁剪，只读取 bbox 内的数据，速度极快
                # list() 会触发实际的读取
                features = list(src.filter(bbox=bbox_tuple))

                if not features:
                    print(f"      (No features found in config area for {layer_name})")
                    return None

                # 手动构建 GeoDataFrame
                gdf = gpd.GeoDataFrame.from_features(features, crs=src.crs)

                # 统一列名: Geofabrik 数据通常用 'fclass' 表示类别
                if 'fclass' in gdf.columns:
                    target_col = 'landuse' if 'landuse' in layer_name.lower() else 'amenity'
                    gdf[target_col] = gdf['fclass']

                # 统一保留关键列
                cols_to_keep = ['geometry', 'name']
                if 'amenity' in gdf.columns: cols_to_keep.append('amenity')
                if 'landuse' in gdf.columns: cols_to_keep.append('landuse')

                return gdf[cols_to_keep]

        except Exception as e:
            print(f"      ❌ Read Error: {e}")
            return None

    # --- 1. 读取 POI 点 ---
    gdf_pts = safe_read_shp(path_poi_pts, "POI Points")
    if gdf_pts is not None:
        gdfs.append(gdf_pts)

    # --- 2. 读取 POI 面 (如大学、商场) ---
    gdf_poly = safe_read_shp(path_poi_poly, "POI Polygons")
    if gdf_poly is not None:
        # 面转点 (质心)
        gdf_poly['geometry'] = gdf_poly.centroid
        gdfs.append(gdf_poly)

    # --- 3. 读取 Landuse (如住宅区) ---
    gdf_land = safe_read_shp(path_landuse, "Landuse")
    if gdf_land is not None:
        gdf_land['geometry'] = gdf_land.centroid
        gdfs.append(gdf_land)

    if not gdfs:
        print("❌ Error: No shapefiles loaded! Check directory or bbox.")
        return gpd.GeoDataFrame()

    # --- 4. 合并所有图层 ---
    print("   -> Merging layers...")
    pois = pd.concat(gdfs, ignore_index=True)

    # --- 5. 投影到 UTM ---
    print("🌍 Projecting POIs to UTM...")
    # 确保原始 CRS 存在 (通常是 EPSG:4326)
    if pois.crs is None:
        pois.set_crs("EPSG:4326", inplace=True)

    # 投影到与路网一致的坐标系 (米)
    pois = pois.to_crs(graph_crs)

    print(f"📊 Total POIs loaded (clipped): {len(pois)}")
    return pois


def get_or_download_pois(graph_crs):
    """
    修改后的入口逻辑：优先读取缓存 -> 其次读取本地 SHP
    """
    poi_cache_path = os.path.join(config.ROOT_DIR, "data", "beijing_pois.parquet")

    # 1. 尝试读缓存
    if os.path.exists(poi_cache_path):
        print("✅ [Cache] Loading POI data from disk (Parquet)...")
        try:
            return gpd.read_parquet(poi_cache_path)
        except:
            print("⚠️ Cache corrupted, rebuilding from source...")

    # 2. 读取本地 Shapefiles
    try:
        pois = load_local_shapefiles(graph_crs)
        if not pois.empty:
            print("💾 Saving processed POI cache...")
            utils.ensure_dir(os.path.dirname(poi_cache_path))
            pois.to_parquet(poi_cache_path)
            return pois
    except Exception as e:
        import traceback
        traceback.print_exc()
        print(f"⚠️ Failed to load local shapefiles: {e}")

    print("❌ Critical: Could not load POIs from Local SHP or Cache.")
    return gpd.GeoDataFrame()


def normalize_node_id(raw_val):
    try:
        if isinstance(raw_val, (int, float)): return int(raw_val)
        if isinstance(raw_val, str):
            if '(' in raw_val and ',' in raw_val:
                t = ast.literal_eval(raw_val)
                return int(t[0]) if isinstance(t, tuple) else int(raw_val)
            else:
                return int(float(raw_val))
    except:
        return None
    return raw_val


def get_edge_geometry(u, v, graph):
    try:
        data = graph[u][v][0]
        if 'geometry' in data:
            return data['geometry'], data
        else:
            u_node = graph.nodes[u]
            v_node = graph.nodes[v]
            line = LineString([(u_node['x'], u_node['y']), (v_node['x'], v_node['y'])])
            return line, data
    except KeyError:
        return None, None


def run_semantic_extraction():
    print("=== 🏗️ 语义特征提取模块启动 (Local Shapefile Mode V3) ===")

    matched_dir = os.path.join(config.ROOT_DIR, "data", "matched")
    output_dir = os.path.join(config.ROOT_DIR, "data", "semantics")
    utils.ensure_dir(output_dir)

    matched_files = glob.glob(os.path.join(matched_dir, "*.csv"))
    if not matched_files:
        print("❌ No matched files found.")
        return

    print("🌍 Loading map graph...")
    map_path = os.path.join(config.ROOT_DIR, "data", "beijing_drive_network.graphml")
    if not os.path.exists(map_path):
        print("❌ Map file missing.")
        return

    graph = ox.load_graphml(map_path)
    graph_proj = ox.project_graph(graph)
    map_crs = graph_proj.graph['crs']

    # --- 加载数据 (会自动走 load_local_shapefiles) ---
    pois = get_or_download_pois(map_crs)

    if pois.empty:
        print("🛑 STOP: No POI data available. Check 'data/external/beijing_shp/' folder.")
        return

    print("🔍 Building POI spatial index...")
    poi_sindex = pois.sindex

    edge_semantic_cache = {}
    print(f"🚀 Starting extraction for {len(matched_files)} files...")

    processed_count = 0

    for i, file_path in enumerate(matched_files):
        file_name = os.path.basename(file_path)
        if (i + 1) % 50 == 0:
            print(f"Processing {i + 1}/{len(matched_files)}... (Cache: {len(edge_semantic_cache)})")

        try:
            df_match = pd.read_csv(file_path)
            results = []

            for _, row in df_match.iterrows():
                u = normalize_node_id(row['edge_u'])
                v = normalize_node_id(row['edge_v'])
                if u is None or v is None: continue

                cache_key = (u, v)
                if cache_key in edge_semantic_cache:
                    results.append(edge_semantic_cache[cache_key])
                    continue

                geom, edge_data = get_edge_geometry(u, v, graph_proj)
                if geom is None: continue

                # 提取 Road Attribute
                highway_type = edge_data.get('highway', 'unknown')
                if isinstance(highway_type, list): highway_type = highway_type[0]

                # 提取 POI
                poi_hits = []
                poi_landuse = []

                buffer_poly = geom.buffer(BUFFER_DIST)

                # 空间查询
                possible_matches_index = list(poi_sindex.intersection(buffer_poly.bounds))
                possible_matches = pois.iloc[possible_matches_index]
                precise_matches = possible_matches[possible_matches.intersects(buffer_poly)]

                if not precise_matches.empty:
                    if 'amenity' in precise_matches.columns:
                        poi_hits = precise_matches['amenity'].dropna().unique().tolist()
                    if 'landuse' in precise_matches.columns:
                        poi_landuse = precise_matches['landuse'].dropna().unique().tolist()

                semantic_record = {
                    'edge_u': u, 'edge_v': v,
                    'highway': highway_type,
                    'length': edge_data.get('length', 0),
                    'poi_amenity': "|".join(poi_hits),
                    'poi_landuse': "|".join(poi_landuse)
                }

                results.append(semantic_record)
                edge_semantic_cache[cache_key] = semantic_record

            if results:
                pd.DataFrame(results).to_csv(os.path.join(output_dir, file_name), index=False)
                processed_count += 1

        except Exception as e:
            print(f"⚠️ Error processing {file_name}: {e}")

    print("-" * 30)
    print(f"🏁 Done! Processed {processed_count} files.")
    print(f"💾 Results saved in: {output_dir}")


if __name__ == "__main__":
    run_semantic_extraction()