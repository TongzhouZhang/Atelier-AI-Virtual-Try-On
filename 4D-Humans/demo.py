import sys
from unittest.mock import MagicMock
sys.modules['pyrender'] = MagicMock()  # 🔥 强制让 pyrender 变成一个假包，彻底封杀 OpenGL

from pathlib import Path
import torch
# ... 下面保持你原来的代码不变 ...

from pathlib import Path
import torch
import argparse
import os
import cv2
import numpy as np
import json
import trimesh

# =========================================================
# 🛠️ 暴力破解 PyTorch 2.6+ 的 weights_only 安全限制
# =========================================================
_original_torch_load = torch.load
def custom_torch_load(*args, **kwargs):
    kwargs['weights_only'] = False
    return _original_torch_load(*args, **kwargs)
torch.load = custom_torch_load
# =========================================================

from hmr2.configs import CACHE_DIR_4DHUMANS
from hmr2.models import HMR2, download_models, load_hmr2, DEFAULT_CHECKPOINT
from hmr2.utils import recursive_to
from hmr2.datasets.vitdet_dataset import ViTDetDataset, DEFAULT_MEAN, DEFAULT_STD

# =========================================================
# 🔥 关键：直接在这里写死纯数学函数，彻底抛弃 renderer.py！
# =========================================================
def cam_crop_to_full(cam_bbox, box_center, box_size, img_size, focal_length=5000.):
    img_w, img_h = img_size[:, 0], img_size[:, 1]
    cx, cy, b = box_center[:, 0], box_center[:, 1], box_size
    w_2, h_2 = img_w / 2., img_h / 2.
    bs = b * cam_bbox[:, 0] + 1e-9
    tz = 2 * focal_length / bs
    tx = (2 * (cx - w_2) / bs) + cam_bbox[:, 1]
    ty = (2 * (cy - h_2) / bs) + cam_bbox[:, 2]
    full_cam = torch.stack([tx, ty, tz], dim=-1)
    return full_cam
# =========================================================

def main():
    import time
    start = time.time()
    parser = argparse.ArgumentParser(description='HMR2 demo code')
    parser.add_argument('--checkpoint', type=str, default=DEFAULT_CHECKPOINT)
    parser.add_argument('--img_folder', type=str, default='example_data/images')
    parser.add_argument('--out_folder', type=str, default='demo_out')
    parser.add_argument('--detector', type=str, default='vitdet', choices=['vitdet', 'regnety'])
    parser.add_argument('--batch_size', type=int, default=1)
    parser.add_argument('--file_type', nargs='+', default=['*.jpg', '*.png'])

    args = parser.parse_args()

    download_models(CACHE_DIR_4DHUMANS)
    model, model_cfg = load_hmr2(args.checkpoint)

    device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
    model = model.to(device)
    model.eval()

    from hmr2.utils.utils_detectron2 import DefaultPredictor_Lazy
    if args.detector == 'vitdet':
        from detectron2.config import LazyConfig
        import hmr2
        cfg_path = Path(hmr2.__file__).parent/'configs'/'cascade_mask_rcnn_vitdet_h_75ep.py'
        detect2_cfg = LazyConfig.load(str(cfg_path))
        detect2_cfg.train.init_checkpoint = "https://dl.fbaipublicfiles.com/detectron2/ViTDet/COCO/cascade_mask_rcnn_vitdet_h/f328730692/model_final_f05665.pkl"
        for i in range(3):
            detect2_cfg.model.roi_heads.box_predictors[i].test_score_thresh = 0.25
        detector = DefaultPredictor_Lazy(detect2_cfg)
    elif args.detector == 'regnety':
        from detectron2 import model_zoo
        from detectron2.config import get_cfg
        detect2_cfg = model_zoo.get_config('new_baselines/mask_rcnn_regnety_4gf_dds_FPN_400ep_LSJ.py', trained=True)
        detect2_cfg.model.roi_heads.box_predictor.test_score_thresh = 0.5
        detect2_cfg.model.roi_heads.box_predictor.test_nms_thresh   = 0.4
        detector       = DefaultPredictor_Lazy(detect2_cfg)

    os.makedirs(args.out_folder, exist_ok=True)

    img_paths = [img for end in args.file_type for img in Path(args.img_folder).glob(end)]

    for img_path in img_paths:
        img_cv2 = cv2.imread(str(img_path))
        det_out = detector(img_cv2)
        det_instances = det_out['instances']
        
        valid_idx = (det_instances.pred_classes==0) & (det_instances.scores > 0.3)
        boxes=det_instances.pred_boxes.tensor[valid_idx].cpu().numpy()

        dataset = ViTDetDataset(model_cfg, img_cv2, boxes)
        dataloader = torch.utils.data.DataLoader(dataset, batch_size=8, shuffle=False, num_workers=0)

        for batch in dataloader:
            batch = recursive_to(batch, device)
            with torch.no_grad():
                out = model(batch)

            pred_cam = out['pred_cam']
            box_center = batch["box_center"].float()
            box_size = batch["box_size"].float()
            img_size = batch["img_size"].float()
            scaled_focal_length = model_cfg.EXTRA.FOCAL_LENGTH / model_cfg.MODEL.IMAGE_SIZE * img_size.max()
            
            # 🔥 这里调用的是我们刚刚在上面自己写的纯数学函数
            pred_cam_t_full = cam_crop_to_full(pred_cam, box_center, box_size, img_size, scaled_focal_length).detach().cpu().numpy()

            batch_size = batch['img'].shape[0]
            for n in range(batch_size):
                img_fn, _ = os.path.splitext(os.path.basename(img_path))
                person_id = int(batch['personid'][n])
                
                # 1. 保存带姿势的原图模型 (使用纯 CPU 的 trimesh)
                verts = out['pred_vertices'][n].detach().cpu().numpy()
                cam_t = pred_cam_t_full[n]
                camera_translation = cam_t.copy()
                
                # 加上相机位移后直接生成 obj
                verts_translated = verts + camera_translation
                tmesh = trimesh.Trimesh(vertices=verts_translated, faces=model.smpl.faces)
                tmesh.export(os.path.join(args.out_folder, f'{img_fn}_{person_id}.obj'))

                # 2. 生成 T-pose 裸模
                betas_t = out['pred_smpl_params']['betas'][n].detach().unsqueeze(0).to(device)
                global_orient_t = torch.eye(3, dtype=torch.float32, device=device).unsqueeze(0).unsqueeze(0)
                body_pose_t = torch.eye(3, dtype=torch.float32, device=device).repeat(1, 23, 1, 1)
                
                with torch.no_grad():
                    smpl_out = model.smpl(betas=betas_t, body_pose=body_pose_t, global_orient=global_orient_t, pose2rot=False)
                    tpose_verts = smpl_out.vertices[0].detach().cpu().numpy()

                # 纯 CPU 保存 T-pose
                tmesh_tpose = trimesh.Trimesh(vertices=tpose_verts, faces=model.smpl.faces)
                tmesh_tpose.export(os.path.join(args.out_folder, f'{img_fn}_{person_id}_tpose.obj'))

                # 3. 保存基因参数 JSON
                betas_list = out['pred_smpl_params']['betas'][n].detach().cpu().numpy().tolist()
                json_path = os.path.join(args.out_folder, f'{img_fn}_{person_id}_betas.json')
                with open(json_path, 'w') as f:
                    json.dump({"betas": betas_list, "gender": "neutral"}, f)

        end = time.time()
        print(end - start)

if __name__ == '__main__':
    main()