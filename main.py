import os
import glob
import subprocess
import base64
import threading
import time
import datetime
import json
import requests
import open3d as o3d
import numpy as np
from scipy.spatial import ConvexHull
from fastapi import FastAPI, File, UploadFile, BackgroundTasks, Form, Body
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response, FileResponse
from pydantic import BaseModel
from typing import List
import shutil
import uuid
import qrcode
import zipfile
import io
import pandas as pd
import urllib.parse
import trimesh

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

TASKS_STATUS = {}

# ================= 1. 数据库读取 =================
DB_PATH = os.path.join(os.getcwd(), "merchants.json")
if not os.path.exists(DB_PATH):
    DB_PATH = "/home/ztzjojo/vton/merchants.json"

def load_db():
    try:
        with open(DB_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception as e:
        print(f"读取数据库失败: {e}")
        return {}

def save_db(db):
    try:
        with open(DB_PATH, "w", encoding="utf-8") as f:
            json.dump(db, f, ensure_ascii=False, indent=2)
        return True
    except Exception as e:
        print(f"写入数据库失败: {e}")
        return False

# ================= 2. 核心算法 =================
def process_body_model(json_path, user_height, user_weight, is_male=True):
    with open(json_path, 'r') as f:
        data = json.load(f)
    betas = np.array(data["betas"], dtype=np.float32)
    
    bmi = user_weight / ((user_height / 100) ** 2)
    fat_offset = betas[0] if len(betas) > 0 else 0
    muscle_offset = betas[2] if len(betas) > 2 else 0
    hip_offset = betas[4] if len(betas) > 4 else 0

    if is_male:
        base_chest = user_height * 0.53
        base_waist = user_height * 0.43
        base_hip = user_height * 0.53
        model_chest = base_chest + (fat_offset * 3.5) + (muscle_offset * 4.0)
        model_waist = base_waist + (fat_offset * 5.0) - (muscle_offset * 2.0)
        model_hip = base_hip + (fat_offset * 4.0) + (hip_offset * 2.0)
        
        if bmi < 20.0:
            real_chest, real_waist, real_hip = user_height * 0.48, user_height * 0.39, user_height * 0.48
        elif bmi > 24.0:
            real_chest = max(model_chest, user_height * 0.53 * 1.08, 105.0)
            real_waist = min(model_waist, user_height * 0.43 * 0.95)
            real_hip = min(max(model_hip, user_height * 0.50), real_chest + 5)
        else:
            real_chest, real_waist, real_hip = model_chest, model_waist, model_hip
        if real_waist >= real_chest: real_waist = real_chest - 5.0

        real_shoulder = user_height * 0.26 + (muscle_offset * 0.8)
        real_neck = real_chest * 0.38
        real_under_bust = real_chest * 0.88
        real_bicep = real_chest * 0.30 + (muscle_offset * 0.5)
        real_forearm = real_chest * 0.22
        real_wrist = real_chest * 0.17
        real_thigh = real_hip * 0.55
        real_knee = real_thigh * 0.65
        real_calf = real_thigh * 0.62
        real_ankle = real_chest * 0.22
    else:
        base_chest = user_height * 0.50
        base_waist = user_height * 0.38
        base_hip = user_height * 0.55
        model_chest = base_chest + (fat_offset * 3.0) + (muscle_offset * 2.0)
        model_waist = base_waist + (fat_offset * 4.0) 
        model_hip = base_hip + (fat_offset * 5.0) + (hip_offset * 3.0)
        
        if bmi < 18.5:
            real_chest, real_waist, real_hip = user_height * 0.46, user_height * 0.35, user_height * 0.51
        elif bmi > 23.0:
            real_chest = max(model_chest, user_height * 0.50 * 1.05)
            real_waist = max(model_waist, user_height * 0.38 * 1.05)
            real_hip = max(model_hip, user_height * 0.55 * 1.05)
        else:
            real_chest, real_waist, real_hip = model_chest, model_waist, model_hip
        if real_hip < real_chest: real_hip = real_chest + 2.0
        if real_waist >= real_chest - 5: real_waist = real_chest - 8.0

        real_shoulder = user_height * 0.23 
        real_neck = real_chest * 0.35
        real_under_bust = real_chest * 0.82 
        real_bicep = real_chest * 0.26
        real_forearm = real_chest * 0.20
        real_wrist = real_chest * 0.15
        real_thigh = real_hip * 0.56
        real_knee = real_thigh * 0.63
        real_calf = real_thigh * 0.60
        real_ankle = real_chest * 0.20

    real_elbow = real_chest * 0.26 
    real_neck_length = user_height * 0.04
    real_arm_length = user_height * 0.325

    print(f"🎯 量体计算完成 ({'男' if is_male else '女'}) -> 胸围:{real_chest:.1f}, 腰围:{real_waist:.1f}, 臀围:{real_hip:.1f}")

    return {
        "身高": round(user_height, 1), "胸围": round(real_chest, 1), "肩宽": round(real_shoulder, 1),
        "颈围": round(real_neck, 1), "下胸围": round(real_under_bust, 1), "腰围": round(real_waist, 1),
        "上臀围": round(real_hip * 0.9, 1), "下臀围": round(real_hip, 1), "臂围": round(real_bicep, 1),
        "肘围": round(real_elbow, 1), "前臂围": round(real_forearm, 1), "手腕围": round(real_wrist, 1),
        "大腿围": round(real_thigh, 1), "膝围": round(real_knee, 1), "小腿围": round(real_calf, 1),
        "踝围": round(real_ankle, 1), "颈长": round(real_neck_length, 1), "手臂长": round(real_arm_length, 1)
    }

# ================= 3. Style3D 交互接口 =================
style3d_lock = threading.Lock()

def get_windows_host_ip():
    try:
        out = subprocess.check_output(
            "powershell.exe -Command \"(Get-NetIPAddress -AddressFamily IPv4 -PrefixOrigin Dhcp).IPAddress\"", 
            shell=True
        ).decode('utf-8')
        ips = [ip.strip() for ip in out.replace('\r', '').split('\n') if ip.strip()]
        if ips: return ips[0]
        ip = subprocess.check_output("ip route show | grep default | awk '{print $3}'", shell=True).decode('utf-8').strip()
        if ip: return ip
    except Exception:
        pass
    return "127.0.0.1"

def send_to_style3d_mcp(data, garment_path, posture="站立", is_male=True):
    win_ip = get_windows_host_ip()
    url = f"http://{win_ip}:57281/mcp"
    print(f"🔗 正在连接 Style3D: {url}")

    if is_male:
        avatar_path = "C:/Users/Public/Documents/Style3D/Asset_2.5/Avatar_V4/Male/Male.savt"
    else:
        avatar_path = "C:/Users/Public/Documents/Style3D/Asset_2.5/Avatar_V4/Female/Female.savt"

    formatted_garment_path = str(garment_path).replace("\\", "/")
    req_id = 0

    def call_api(api_method, api_data):
        nonlocal req_id
        req_id += 1
        payload = {
            "jsonrpc": "2.0", "id": req_id, "method": "tools/call",
            "params": {"name": "CallApi", "arguments": {"method": api_method, "data": api_data}}
        }
        try:
            resp = requests.post(url, json=payload, timeout=300)
            ret = resp.json()
            if "result" in ret:
                is_err = ret["result"].get("isError", False)
                text_content = ret["result"]["content"][0].get("text", "")
                if is_err: return False, text_content
                return True, text_content
            return False, f"未知返回: {ret}"
        except Exception as e:
            return False, f"网络错误: {str(e)}"

    with style3d_lock:
        print("🔒 已获取 Style3D 渲染锁，开始渲染流程...")
        success, msg = call_api("Avatar.Open", {"file": {"path": avatar_path}})
        if not success: return False, f"打开模特失败: {msg}"

        success, msg = call_api("Avatar.GetAllIds", {})
        if not success: return False, f"获取模特 ID 失败: {msg}"
        try:
            avatar_ids = json.loads(msg).get("avatarIds", [])
            avatar_id = avatar_ids[0] if avatar_ids else None
            if not avatar_id: return False, "获取模特 ID 失败: ID 列表为空"
        except: return False, f"解析模特 ID 失败: {msg}"

        target_measurements = {
            "Height": data['身高'] * 10.0, "Bust": data['胸围'] * 10.0, "Shoulder Width": data['肩宽'] * 10.0,
            "Neck": data['颈围'] * 10.0, "Under Bust": data['下胸围'] * 10.0, "Waist": data['腰围'] * 10.0,
            "Upper Hip": data['上臀围'] * 10.0, "Under Hip": data['下臀围'] * 10.0, "Bicep": data['臂围'] * 10.0,
            "Elbow": data['肘围'] * 10.0, "Forearm": data['前臂围'] * 10.0, "Wrist": data['手腕围'] * 10.0, 
            "Thigh": data['大腿围'] * 10.0, "Knee": data['膝围'] * 10.0, "Calf": data['小腿围'] * 10.0, 
            "Ankle": data['踝围'] * 10.0, "Neck Length": data['颈长'] * 10.0, "Arm Length": data['手臂长'] * 10.0
        }
        
        success, msg = call_api("Avatar.FitMeasurements", {"avatarId": avatar_id, "measurements": target_measurements})
        if not success: return False, f"调整尺寸失败: {msg}"

        success, msg = call_api("Project.OpenGarment", {"file": {"path": formatted_garment_path}})
        if not success: return False, f"加载服装失败: {msg}"

        success, msg = call_api("Simulation.StartSimulation", {})
        if not success: return False, f"开始模拟失败: {msg}"
        time.sleep(3.0)

                # ================= 🔥 姿态切换逻辑（男女绝对路径） =================
        # ================= 🔥 姿态切换逻辑（绝对路径写死版） =================
                # ================= 🔥 姿态切换逻辑（极简名字版） =================
        if posture in ["坐姿", "抬腿", "抬臂"]:
            if posture == "坐姿":
                target_pose = "sit"
            elif posture == "抬腿":
                target_pose = "liftleg"
            elif posture == "抬臂":
                target_pose = "liftArm"  # 👈 直接写名字，不加绝对路径

            print(f"⏳ 正在尝试切换至姿势: {target_pose} ...")
            success, msg = call_api("Avatar.SetAvatarPose", {"avatarId": avatar_id, "poseName": target_pose})
            
            if not success: 
                return False, f"姿态切换失败: {msg}"
                
            time.sleep(12.0)
        # ========================================================================
        # ========================================================================

        call_api("Simulation.Stop", {})
        for i in range(15):
            time.sleep(1.0)
            success, msg = call_api("Simulation.IsRunning", {})
            if success:
                try:
                    if not json.loads(msg).get("running", True): break
                except: pass

        time.sleep(2.0)

        unique_filename = f"final_output_{uuid.uuid4().hex[:8]}.glb"
        win_export_path = f"C:/Users/Public/Documents/Style3D/{unique_filename}"
        
        export_data = {
            "filePath": win_export_path,
            "excludeHiddenPatterns": True, "excludeHiddenAssets": True, "excludeHiddenAvatars": True, "excludeHiddenProps": True,
            "exportIndependentAsset": False, "keepOriginAssetLocation": True, "compressionEnabled": False,
            "targetResolutionRatio": 100, "maxResolution": 4096, "jpegQuality": "High", "pngQuality": "High",
            "meshCompression": "Auto", "detailSize": 1.0, "isZip": False, "mergeColorAndDiffuse": True,
            "mergeType": "Default", "isMergeTopstitchVertex": False, "isAutoRename": True,
            "thick": False, "unit": "Millimeter", "scale": 100.0,
            "xAxis": "X", "yAxis": "Y", "zAxis": "Z", "xAxisInverted": False, "yAxisInverted": False, "zAxisInverted": False,
            "unified": False, "bakingTexture": False, "bakingNormal": False, "bakingRoughness": False,
            "bakingMetalness": False, "bakingTransparent": False, "bakingAO": False,
            "export2DTrim": False, "bakingSize": 1024, "bleedingSize": 4,
            "exportAvatars": True, "exportClothPieces": True
        }

        for attempt in range(3):
            success, msg = call_api("Project.ExportGltf", export_data)
            if success: break
            time.sleep(3.0)

        if not success: return False, f"导出失败: {msg}"
        
        if os.path.exists("/mnt/c"):
            glb_local_path = f"/mnt/c/Users/Public/Documents/Style3D/{unique_filename}"
        else:
            glb_local_path = win_export_path
            
        if os.path.exists(glb_local_path):
            with open(glb_local_path, "rb") as f:
                glb_base64 = base64.b64encode(f.read()).decode("utf-8")
            os.remove(glb_local_path)
            return True, glb_base64
        else:
            return False, "未能找到生成的 GLB 文件"

# ================= 4. 后台任务 =================
def run_ai_task(task_id: str, temp_img_path: str, user_height: float, user_weight: float, is_male: bool):
    try:
        in_dir = "/home/ztzjojo/vton/web_in"
        if os.path.exists(in_dir): shutil.rmtree(in_dir)
        os.makedirs(in_dir, exist_ok=True)
        clean_img_path = os.path.join(in_dir, "input.jpg")
        shutil.copyfile(temp_img_path, clean_img_path)

        print(f"🚀 发送图片给常驻 AI 服务...")
        resp = requests.post("http://127.0.0.1:8001/infer", json={"img_path": clean_img_path}, timeout=60)
        res_data = resp.json()
        
        if not res_data.get("success"):
            raise Exception(f"AI 推理失败: {res_data.get('msg')}")

        betas_list = res_data["betas"]
        temp_json_path = os.path.join(in_dir, "temp_betas.json")
        with open(temp_json_path, 'w') as f:
            json.dump({"betas": betas_list, "gender": "neutral"}, f)

        body_data = process_body_model(temp_json_path, user_height, user_weight, is_male)
        TASKS_STATUS[task_id] = {"status": "done", "data": body_data}
        
    except Exception as e:
        print(f"❌ 后台任务发生崩溃: {e}")
        TASKS_STATUS[task_id] = {"status": "error", "message": str(e)}

# ================= 5. API 路由 =================
@app.get("/", response_class=FileResponse)
async def read_index():
    return "index.html"

@app.get("/merchant", response_class=FileResponse)
async def read_merchant():
    return "merchant.html"

@app.get("/platform", response_class=FileResponse)
async def read_platform():
    return "platform.html"

@app.get("/api/products")
async def get_products():
    db = load_db()
    if not db: return {}
    first_merchant_key = list(db.keys())[0]
    return db[first_merchant_key].get('products', {})

@app.post("/api/merchant/login")
async def merchant_login(body: dict = Body(...)):
    key = body.get("key")
    if not key: return {"success": False, "msg": "密钥不能为空"}
    db = load_db()
    if key not in db: return {"success": False, "msg": "密钥无效"}
    return {"success": True, "key": key, "merchant": db[key]}

@app.post("/api/merchant/update")
async def merchant_update(body: dict = Body(...)):
    key = body.get("key")
    new_products = body.get("products")
    if not key or new_products is None: return {"success": False, "msg": "参数不全"}
    db = load_db()
    if key not in db: return {"success": False, "msg": "密钥无效"}
    db[key]["products"] = new_products
    ok = save_db(db)
    if ok: return {"success": True}
    else: return {"success": False, "msg": "写入数据库失败"}

@app.post("/api/generate_body")
async def generate_body(
    background_tasks: BackgroundTasks,
    image: UploadFile = File(...),
    height: float = Form(...),
    weight: float = Form(...),
    is_male: bool = Form(...)
):
    task_id = str(int(time.time()))
    TASKS_STATUS[task_id] = {"status": "processing"}

    temp_img_path = os.path.join(os.getcwd(), f"temp_{task_id}.jpg")
    with open(temp_img_path, "wb") as f:
        f.write(await image.read())

    background_tasks.add_task(run_ai_task, task_id, temp_img_path, height, weight, is_male)
    return {"task_id": task_id}

@app.get("/api/check_status/{task_id}")
async def check_status(task_id: str):
    task = TASKS_STATUS.get(task_id)
    if not task:
        return JSONResponse(status_code=404, content={"error": "Task not found"})
    return task

STYLE3D_TASKS = {}

def run_style3d_task(task_id, body_data, posture, is_male, garment_path):
    try:
        success, glb_data = send_to_style3d_mcp(body_data, garment_path, posture, is_male)
        if success:
            STYLE3D_TASKS[task_id] = {"status": "done", "glb": glb_data}
        else:
            STYLE3D_TASKS[task_id] = {"status": "error", "msg": glb_data}
    except Exception as e:
        STYLE3D_TASKS[task_id] = {"status": "error", "msg": str(e)}

@app.post("/api/run_style3d")
async def run_style3d(payload: dict, background_tasks: BackgroundTasks):
    body_data = payload.get("body_data")
    posture = payload.get("posture", "站立")
    is_male = payload.get("is_male", True)
    product_id = payload.get("product_id")
    size = payload.get("size")

    db = load_db()
    garment_path = ""
    try:
        first_merchant_key = list(db.keys())[0]
        prod = db[first_merchant_key]['products'].get(product_id)
        if prod: garment_path = prod['sizes'][size]['path']
    except Exception as e:
        print(f"查找衣服失败: {e}")

    if not garment_path: return {"success": False, "msg": "未找到该商品和尺码的路径"}

    task_id = str(int(time.time()))
    STYLE3D_TASKS[task_id] = {"status": "queuing"}
    
    background_tasks.add_task(run_style3d_task, task_id, body_data, posture, is_male, garment_path)
    
    return {"success": True, "task_id": task_id}

@app.get("/api/check_style3d/{task_id}")
async def check_style3d(task_id: str):
    task = STYLE3D_TASKS.get(task_id)
    if not task:
        return JSONResponse(status_code=404, content={"error": "Task not found"})
    return task

def find_main_garment(local_dir: str, win_prefix: str, subdir: str):
    priorities = [".sgar", ".pacx", ".obj", ".dxf"]
    for ext in priorities:
        for root, dirs, files in os.walk(local_dir):
            for f in sorted(files):
                if f.lower().endswith(ext):
                    rel = os.path.relpath(os.path.join(root, f), local_dir)
                    rel_win = rel.replace("\\", "/")
                    return f"{win_prefix}/{subdir}/{rel_win}"
    return None

@app.post("/api/merchant/add_product")
async def add_product(
    key: str = Form(...), name: str = Form(...), category: str = Form(...),
    fabric_style: str = Form(...), size: str = Form(...), measurement: float = Form(...),
    taobao_url: str = Form(""), file: UploadFile = File(None)
):
    try:
        db = load_db()
        if key not in db:
            return {"success": False, "msg": "密钥无效"}

        existing_pid = None
        for pid, p in db[key]['products'].items():
            if p.get('name') == name and p.get('category') == category:
                existing_pid = pid
                break

        pid = existing_pid if existing_pid else f"prod_{str(uuid.uuid4())[:8]}"

        path_win = "C:/Users/Public/Documents/Style3D/Asset_2.5/Garment/Male/Man_Pants.sgar"
        saved_info = ""
        current_time = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        # 检查是否为编辑时不上传文件
        existing_size_info = None
        if pid in db[key]['products'] and size in db[key]['products'][pid]['sizes']:
            existing_size_info = db[key]['products'][pid]['sizes'][size]

        if file and file.filename:
            try:
                if os.path.exists("/mnt/c"):
                    save_dir = "/mnt/c/Users/Public/Documents/Style3D/Asset_2.5/Garment/Uploads"
                    win_prefix = "C:/Users/Public/Documents/Style3D/Asset_2.5/Garment/Uploads"
                else:
                    save_dir = "C:/Users/Public/Documents/Style3D/Asset_2.5/Garment/Uploads"
                    win_prefix = "C:/Users/Public/Documents/Style3D/Asset_2.5/Garment/Uploads"

                os.makedirs(save_dir, exist_ok=True)
                file_path = os.path.join(save_dir, file.filename)
                with open(file_path, "wb") as buffer:
                    shutil.copyfileobj(file.file, buffer)

                if file.filename.lower().endswith(".zip"):
                    subdir = os.path.splitext(file.filename)[0]
                    extract_dir = os.path.join(save_dir, subdir)
                    os.makedirs(extract_dir, exist_ok=True)
                    with zipfile.ZipFile(file_path, "r") as zf:
                        zf.extractall(extract_dir)

                    main_win = find_main_garment(extract_dir, win_prefix, subdir)
                    if main_win:
                        path_win = main_win
                        saved_info = f"已解压，主文件：{os.path.basename(main_win)}"
                    else:
                        path_win = f"{win_prefix}/{file.filename}"
                        saved_info = "已上传 zip，但未找到主文件（.sgar/.pacx/.obj）"
                else:
                    path_win = f"{win_prefix}/{file.filename}"
                    saved_info = f"已保存：{file.filename}"
            except Exception as e:
                print("❌ 文件保存失败：", e)
                return {"success": False, "msg": f"文件保存失败：{str(e)}"}
        else:
            # 编辑模式：没传新文件，保留原路径和原时间
            if existing_size_info:
                path_win = existing_size_info.get("path", path_win)
                current_time = existing_size_info.get("upload_time", current_time)
                saved_info = "已更新信息（保留原文件）"
            else:
                return {"success": False, "msg": "新增商品必须上传纸样文件"}

        if pid not in db[key]['products']:
            db[key]['products'][pid] = {
                "name": name, "category": category, "image": "tshirt.png",
                "fabric_style": fabric_style, "taobao_url": taobao_url,
                "sizes": {}
            }
        else:
            # 更新商品级别的信息
            db[key]['products'][pid]['fabric_style'] = fabric_style
            db[key]['products'][pid]['taobao_url'] = taobao_url

        db[key]['products'][pid]['sizes'][size] = {
            "chest": measurement if category == "top" else 0,
            "waist": measurement if category == "pants" else 0,
            "path": path_win,
            "upload_time": current_time
        }

        save_db(db)
        return {"success": True, "msg": saved_info}
    except Exception as e:
        print("add_product 全局异常：", e)
        return {"success": False, "msg": f"服务异常：{str(e)}"}

class DownloadZipRequest(BaseModel):
    selected_items: List[str] = []

@app.post("/api/merchant/download_zip")
async def download_zip(req: DownloadZipRequest, key: str):
    try:
        db = load_db()
        if key not in db: return JSONResponse(status_code=404, content={"error": "Invalid key"})

        products = db[key].get('products', {})
        zip_buffer = io.BytesIO()
        excel_data = []
        BASE_URL = "https://zhiyi3d.com"

        with zipfile.ZipFile(zip_buffer, "w", zipfile.ZIP_DEFLATED) as zip_file:
            for pid, prod in products.items():
                for size in prod['sizes'].keys():
                    item_id = f"{pid}|{size}"
                    if req.selected_items and item_id not in req.selected_items:
                        continue

                    h5_url = f"{BASE_URL}/?product={pid}&size={size}"
                    excel_data.append({
                        "商品名称": prod['name'], "尺码": size, "专属试穿链接": h5_url,
                        "使用说明": "请长按识别二维码，或复制链接至手机浏览器打开。"
                    })

                    qr = qrcode.QRCode(version=1, box_size=10, border=4)
                    qr.add_data(h5_url)
                    qr.make(fit=True)
                    img = qr.make_image(fill_color="black", back_color="white")

                    img_buffer = io.BytesIO()
                    img.save(img_buffer, format="PNG")
                    img_buffer.seek(0)
                    zip_file.writestr(f"{prod['name']}_{size}码_试穿码.png", img_buffer.read())

            df_excel = pd.DataFrame(excel_data)
            excel_buffer = io.BytesIO()
            with pd.ExcelWriter(excel_buffer, engine='openpyxl') as writer:
                df_excel.to_excel(writer, index=False, sheet_name='试穿链接')
            excel_buffer.seek(0)
            zip_file.writestr("专属物料表.xlsx", excel_buffer.read())

        zip_buffer.seek(0)
        filename = "ATELIER_AI_物料包.zip"
        encoded_filename = urllib.parse.quote(filename)
        
        return Response(
            content=zip_buffer.getvalue(),
            media_type="application/zip",
            headers={
                "Content-Disposition": f"attachment; filename=ATELIER_AI_Materials.zip; filename*=UTF-8''{encoded_filename}"
            }
        )
    except Exception as e:
        print("download zip error: ", e)
        return JSONResponse(status_code=500, content={"success": False, "msg": f"打包失败: {str(e)}"})

# ================= 纸样文件 · 超级管理员接口 =================
ADMIN_PWD = "7sK9$pR2"

def win_to_local(win_path: str) -> str:
    if not win_path:
        return ""
    p = win_path.replace("\\", "/")
    if os.path.exists("/mnt/c") and p.startswith("C:/"):
        return "/mnt/c/" + p[3:]
    return p

def collect_all_garments(db):
    rows = []
    for m_key, m_info in db.items():
        merchant_name = m_info.get("merchant_name", m_key)
        for pid, prod in m_info.get("products", {}).items():
            for size, size_info in prod.get("sizes", {}).items():
                win_path = size_info.get("path", "")
                local = win_to_local(win_path)
                exists = bool(local) and os.path.exists(local)
                rows.append({
                    "merchant_key": m_key,
                    "merchant_name": merchant_name,
                    "product_id": pid,
                    "product_name": prod.get("name", ""),
                    "category": prod.get("category", ""),
                    "fabric_style": prod.get("fabric_style", ""),
                    "size": size,
                    "file_name": os.path.basename(local) if local else "",
                    "file_size_kb": round(os.path.getsize(local) / 1024, 1) if exists else 0,
                    "exists": exists,
                    "upload_time": size_info.get("upload_time", "未知时间"),
                    "taobao_url": prod.get("taobao_url", "")
                })
    return rows

@app.post("/api/admin/login")
async def admin_login(body: dict = Body(...)):
    if body.get("password") != ADMIN_PWD:
        return {"success": False, "msg": "密码错误"}
    return {"success": True, "db": load_db()}

@app.get("/api/admin/garments")
async def admin_list_garments():
    return {"success": True, "garments": collect_all_garments(load_db())}

@app.get("/api/admin/download_garment")
async def admin_download_garment(merchant_key: str, product_id: str, size: str):
    db = load_db()
    try:
        prod = db[merchant_key]["products"][product_id]
        win_path = prod["sizes"][size]["path"]
    except (KeyError, TypeError):
        return JSONResponse(status_code=404, content={"success": False, "msg": "找不到该纸样记录"})

    local_path = win_to_local(win_path)
    if not local_path or not os.path.exists(local_path):
        return JSONResponse(status_code=404, content={"success": False, "msg": "文件不存在"})

    merchant_name = db[merchant_key].get("merchant_name", merchant_key)
    download_name = f"{merchant_name}_{prod.get('name','商品')}_{size}码_{os.path.basename(local_path)}"
    encoded = urllib.parse.quote(download_name)

    with open(local_path, "rb") as f:
        content = f.read()

    return Response(
        content=content,
        media_type="application/octet-stream",
        headers={"Content-Disposition": f"attachment; filename*=UTF-8''{encoded}"}
    )

@app.post("/api/admin/update_garment")
async def admin_update_garment(
    password: str = Form(...),
    merchant_key: str = Form(...),
    product_id: str = Form(...),
    size: str = Form(...),
    file: UploadFile = File(...)
):
    if password != ADMIN_PWD:
        return {"success": False, "msg": "密码错误"}
        
    db = load_db()
    if merchant_key not in db or product_id not in db[merchant_key]['products']:
        return {"success": False, "msg": "找不到指定商品"}
        
    try:
        if os.path.exists("/mnt/c"):
            save_dir = "/mnt/c/Users/Public/Documents/Style3D/Asset_2.5/Garment/Uploads"
            win_prefix = "C:/Users/Public/Documents/Style3D/Asset_2.5/Garment/Uploads"
        else:
            save_dir = "C:/Users/Public/Documents/Style3D/Asset_2.5/Garment/Uploads"
            win_prefix = "C:/Users/Public/Documents/Style3D/Asset_2.5/Garment/Uploads"
            
        os.makedirs(save_dir, exist_ok=True)
        file_path = os.path.join(save_dir, file.filename)
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
            
        db[merchant_key]['products'][product_id]['sizes'][size]['path'] = f"{win_prefix}/{file.filename}"
        db[merchant_key]['products'][product_id]['sizes'][size]['upload_time'] = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        
        save_db(db)
        return {"success": True, "msg": f"成功替换为：{file.filename}"}
    except Exception as e:
        return {"success": False, "msg": str(e)}

@app.post("/api/admin/update_merchant_name")
async def admin_update_merchant_name(body: dict = Body(...)):
    if body.get("password") != ADMIN_PWD:
        return {"success": False, "msg": "密码错误"}
    key = body.get("merchant_key")
    new_name = body.get("new_name")
    
    db = load_db()
    if key in db:
        db[key]["merchant_name"] = new_name
        save_db(db)
        return {"success": True, "msg": "修改成功"}
    return {"success": False, "msg": "商户不存在"}

@app.post("/api/admin/add_merchant")
async def admin_add_merchant(body: dict = Body(...)):
    if body.get("password") != ADMIN_PWD:
        return {"success": False, "msg": "密码错误"}
    
    merchant_name = body.get("merchant_name")
    if not merchant_name:
        return {"success": False, "msg": "商户名称不能为空"}
        
    db = load_db()
    new_key = f"KEY_{uuid.uuid4().hex[:6].upper()}"
    while new_key in db:
        new_key = f"KEY_{uuid.uuid4().hex[:6].upper()}"
        
    db[new_key] = {
        "merchant_name": merchant_name,
        "products": {}
    }
    
    if save_db(db):
        return {"success": True, "msg": "创建成功", "new_key": new_key}
    else:
        return {"success": False, "msg": "写入数据库失败"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=False)