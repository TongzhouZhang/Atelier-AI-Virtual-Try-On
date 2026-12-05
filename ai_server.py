import os
import sys
import json
import uvicorn
import time
import gc
import torch
import cv2
import numpy as np
from fastapi import FastAPI
from pydantic import BaseModel
from pathlib import Path

# =========================================================
# 🛠️ 破解 PyTorch 2.6+ 的 weights_only 限制
# =========================================================
_original_torch_load = torch.load
def custom_torch_load(*args, **kwargs):
    kwargs['weights_only'] = False
    return _original_torch_load(*args, **kwargs)
torch.load = custom_torch_load

# 把 4D-Humans 目录加入路径
os.chdir("/home/ztzjojo/vton/4D-Humans")
sys.path.insert(0, "/home/ztzjojo/vton/4D-Humans")

# =========================================================
# 🚫 终极拦截：强制禁止渲染器加载
# =========================================================
import hmr2.models.hmr2 as hmr2_module
_original_init = hmr2_module.HMR2.__init__
def new_init(self, cfg, init_renderer=False):
    _original_init(self, cfg, init_renderer=init_renderer)
hmr2_module.HMR2.__init__ = new_init

from hmr2.models import load_hmr2, DEFAULT_CHECKPOINT
from hmr2.datasets.vitdet_dataset import ViTDetDataset
from hmr2.utils import recursive_to
import hmr2

app = FastAPI()
print("🚀 正在初始化 AI 模型 (商用极速版)...")
device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')

# 1. 加载 4D-Humans 体型模型
model, model_cfg = load_hmr2(DEFAULT_CHECKPOINT)
model = model.to(device)
model.eval()

# =========================================================
# 🔥 2. 核心替换：使用 YOLOv8 替换沉重的 Detectron2
# =========================================================
from ultralytics import YOLO
print("⏳ 正在加载 YOLOv8 检测器...")
# 首次运行会自动下载 yolov8n.pt (极轻量级模型，只有 6MB)
yolo_model = YOLO("yolov8n.pt") 
yolo_model.to(device)

print("✅ AI 模型与检测器加载完毕，服务已就绪！")

class ImageRequest(BaseModel):
    img_path: str

@app.post("/infer")
async def infer(req: ImageRequest):
    try:
        t0 = time.time()
        print(f"\n[1] 开始读取图片: {req.img_path}")
        
        img_cv2 = cv2.imread(req.img_path)
        if img_cv2 is None:
            return {"success": False, "msg": "图片读取失败"}

        # 长边限制在 800 像素 (商用画质和速度的平衡点)
        h, w = img_cv2.shape[:2]
        if max(h, w) > 800:
            scale = 800.0 / max(h, w)
            img_cv2 = cv2.resize(img_cv2, (int(w * scale), int(h * scale)))

        t1 = time.time()
        print(f"[2] 图片读取完成，耗时: {t1-t0:.2f}秒，分辨率: {img_cv2.shape}")

        # 🔥 使用 YOLO 进行极速检测
        results = yolo_model(img_cv2, classes=[0], verbose=False) # classes=[0] 表示只检测人
        boxes = results[0].boxes.xyxy.cpu().numpy() # 获取 [x1, y1, x2, y2] 格式的框
        
        t2 = time.time()
        print(f"[3] YOLO 人体检测完成，耗时: {t2-t1:.2f}秒，检测到 {len(boxes)} 个人")

        if len(boxes) == 0:
            return {"success": False, "msg": "未检测到人体，请确保照片清晰且包含全身"}

        # 构造给 4D-Humans 用的输入数据
        dataset = ViTDetDataset(model_cfg, img_cv2, boxes)
        dataloader = torch.utils.data.DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)

        betas_list = []
        for batch in dataloader:
            batch = recursive_to(batch, device)
            with torch.no_grad():
                out = model(batch)
            
            # 提取体型基因参数
            betas = out['pred_smpl_params']['betas'][0].detach().cpu().numpy().tolist()
            betas_list.append(betas)
            break 

        t3 = time.time()
        print(f"[4] HMR2 体型推理完成，耗时: {t3-t2:.2f}秒")
        print(f"✅ 总耗时: {t3-t0:.2f}秒")

        # 🔥 清理显存
        del results, boxes, dataset, dataloader, batch, out
        gc.collect()
        torch.cuda.empty_cache()

        return {"success": True, "betas": betas_list[0]}
        
    except Exception as e:
        gc.collect()
        torch.cuda.empty_cache()
        return {"success": False, "msg": str(e)}

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8001)