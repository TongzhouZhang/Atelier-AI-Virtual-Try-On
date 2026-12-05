import os
import sys
import json
import shutil
import subprocess
import numpy as np
import open3d as o3d

# ---------- 配置 ----------
VOXEL_SIZE = 0.01          # 1cm 降采样
STAT_NB = 20
STAT_STD = 2.0
PLANE_DIST = 0.02          # 地面平面阈值
DBSCAN_EPS = 0.03
DBSCAN_MIN = 30
ICP_DIST = 0.05


def load_scan(path):
    """读取 PLY 或 OBJ，统一转成点云"""
    if path.lower().endswith('.ply'):
        pcd = o3d.io.read_point_cloud(path)
    elif path.lower().endswith('.obj'):
        mesh = o3d.io.read_triangle_mesh(path)
        pcd = mesh.sample_points_uniformly(number_of_points=200000)
    else:
        raise ValueError('只支持 PLY 或 OBJ')

    if not pcd.has_points():
        raise ValueError('点云为空')
    return pcd


def clean_pcd(pcd):
    """降采样 + 去离群点"""
    pcd = pcd.voxel_down_sample(VOXEL_SIZE)
    pcd, _ = pcd.remove_statistical_outlier(
        nb_neighbors=STAT_NB, std_ratio=STAT_STD
    )
    return pcd


def remove_background(pcd):
    """去地面 + DBSCAN 聚类，保留最大人体簇"""
    # 1. 去掉地面
    plane_model, inliers = pcd.segment_plane(
        distance_threshold=PLANE_DIST,
        ransac_n=3,
        num_iterations=1000
    )
    pcd_no_plane = pcd.select_by_index(inliers, invert=True)

    # 2. 聚类
    labels = np.array(
        pcd_no_plane.cluster_dbscan(
            eps=DBSCAN_EPS, min_points=DBSCAN_MIN
        )
    )

    if labels.size == 0:
        return pcd_no_plane

    unique, counts = np.unique(labels[labels >= 0], return_counts=True)
    if len(unique) == 0:
        return pcd_no_plane

    # 3. 保留最大簇
    largest = unique[np.argmax(counts)]
    idx = np.where(labels == largest)[0]
    body = pcd_no_plane.select_by_index(idx)
    return body


def estimate_smpl_from_photo(photo_path, out_dir):
    """
    调用 4D-Humans 从照片估计 SMPL。
    你需要先把 4D-Humans clone 到当前目录，并下载权重。
    返回生成的 smpl.obj 路径。
    """
    smpl_obj = os.path.join(out_dir, 'smpl_from_photo.obj')

    # 如果已经有，就直接用
    if os.path.exists(smpl_obj):
        return smpl_obj

    # 调用 4D-Humans demo，具体参数按你 clone 的版本改
    cmd = [
        'python', 'demo.py',
        '--img_path', photo_path,
        '--out_path', out_dir,
    ]
    try:
        subprocess.run(cmd, cwd='4D-Humans', check=True)
    except Exception as e:
        raise RuntimeError(
            f'调用 4D-Humans 失败，请检查 4D-Humans 环境和权重。错误: {e}'
        )

    # 找到 4D-Humans 输出的 obj，重命名成 smpl_from_photo.obj
    candidates = [
        f for f in os.listdir(out_dir)
        if f.endswith('.obj') and f != 'smpl_from_photo.obj'
    ]
    if not candidates:
        raise FileNotFoundError('4D-Humans 没有生成 OBJ 文件')

    src = os.path.join(out_dir, candidates[0])
    shutil.move(src, smpl_obj)
    return smpl_obj


def load_mesh(path):
    mesh = o3d.io.read_triangle_mesh(path)
    if not mesh.has_vertices():
        raise ValueError('SMPL 网格为空')
    mesh.compute_vertex_normals()
    return mesh


def align_smpl_to_body(smpl_mesh, body_pcd):
    """
    把 SMPL 网格对齐到扫描人体点云。
    步骤：中心对齐 -> 高度比估计尺度 -> ICP 精配准
    """
    smpl = o3d.geometry.TriangleMesh(smpl_mesh)
    body = o3d.geometry.PointCloud(body_pcd)

    # 1. 中心对齐
    smpl_center = smpl.get_center()
    body_center = body.get_center()
    smpl.translate(-smpl_center)
    body.translate(-body_center)

    # 2. 用高度比估计尺度
    smpl_bbox = smpl.get_axis_aligned_bounding_box()
    body_bbox = body.get_axis_aligned_bounding_box()
    smpl_height = smpl_bbox.get_extent()[1]
    body_height = body_bbox.get_extent()[1]
    scale = body_height / smpl_height if smpl_height > 0 else 1.0
    smpl.scale(scale, center=(0, 0, 0))

    # 3. ICP 精配准
    init = np.eye(4)
    reg = o3d.pipelines.registration.registration_icp(
        smpl,
        body,
        ICP_DIST,
        init,
        o3d.pipelines.registration.TransformationEstimationPointToPoint(),
        o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=200)
    )
    smpl.transform(reg.transformation)
    return smpl, scale, reg


def compute_height(mesh):
    """用包围盒 Y 轴高度作为身高，单位米"""
    bbox = mesh.get_axis_aligned_bounding_box()
    return float(bbox.get_extent()[1])


def run_pipeline(scan_path, photo_path, out_dir):
    os.makedirs(out_dir, exist_ok=True)

    # 1. 读取 + 去背景
    pcd = load_scan(scan_path)
    pcd = clean_pcd(pcd)
    body = remove_background(pcd)
    body_ply = os.path.join(out_dir, 'body.ply')
    o3d.io.write_point_cloud(body_ply, body)

    # 2. 从照片估计 SMPL
    smpl_obj = estimate_smpl_from_photo(photo_path, out_dir)

    # 3. 对齐 + 尺度校正
    smpl_mesh = load_mesh(smpl_obj)
    aligned, scale, reg = align_smpl_to_body(smpl_mesh, body)
    smpl_out = os.path.join(out_dir, 'smplx.obj')
    o3d.io.write_triangle_mesh(smpl_out, aligned)

    # 4. 身高
    height_m = compute_height(aligned)

    result = {
        'body_ply': body_ply,
        'smplx_obj': smpl_out,
        'height_m': height_m,
        'height_cm': height_m * 100,
        'scale': scale,
        'icp_fitness': reg.fitness,
        'icp_rmse': reg.inlier_rmse,
    }

    with open(os.path.join(out_dir, 'result.json'), 'w') as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    return result


if __name__ == '__main__':
    if len(sys.argv) != 4:
        print('用法: python pipeline.py scan.ply photo.jpg out_dir')
        sys.exit(1)

    scan_path, photo_path, out_dir = sys.argv[1], sys.argv[2], sys.argv[3]
    res = run_pipeline(scan_path, photo_path, out_dir)
    print(json.dumps(res, indent=2, ensure_ascii=False))