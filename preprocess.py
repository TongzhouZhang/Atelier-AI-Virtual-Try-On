import open3d as o3d
import numpy as np

def load_and_clean(path, voxel=0.01):
    if path.endswith('.ply'):
        pcd = o3d.io.read_point_cloud(path)
    elif path.endswith('.obj'):
        mesh = o3d.io.read_triangle_mesh(path)
        pcd = mesh.sample_points_uniformly(number_of_points=200000)
    else:
        raise ValueError
    pcd = pcd.voxel_down_sample(voxel)
    pcd, _ = pcd.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)
    return pcd

def remove_background(pcd, distance_threshold=0.02, eps=0.03, min_points=30):
    # 去地面
    plane_model, inliers = pcd.segment_plane(distance_threshold=distance_threshold,
                                             ransac_n=3, num_iterations=1000)
    pcd_no_plane = pcd.select_by_index(inliers, invert=True)
    # 聚类
    labels = np.array(pcd_no_plane.cluster_dbscan(eps=eps, min_points=min_points))
    if labels.size == 0:
        return pcd_no_plane
    # 最大簇
    unique, counts = np.unique(labels[labels>=0], return_counts=True)
    if len(unique)==0:
        return pcd_no_plane
    largest = unique[np.argmax(counts)]
    idx = np.where(labels == largest)[0]
    body = pcd_no_plane.select_by_index(idx)
    return body

def save_pcd(pcd, path):
    o3d.io.write_point_cloud(path, pcd)