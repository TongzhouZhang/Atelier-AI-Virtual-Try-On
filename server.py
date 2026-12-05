from fastapi import FastAPI, UploadFile, File
from fastapi.responses import JSONResponse
import shutil
import os
import uuid
from pipeline import run_pipeline

app = FastAPI()

UPLOAD_DIR = 'uploads'
OUT_DIR = 'out'
os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)


@app.post("/upload")
async def upload(scan: UploadFile = File(...), photo: UploadFile = File(...)):
    task_id = str(uuid.uuid4())

    scan_path = os.path.join(UPLOAD_DIR, f"{task_id}.ply")
    photo_path = os.path.join(UPLOAD_DIR, f"{task_id}.jpg")

    with open(scan_path, 'wb') as f:
        shutil.copyfileobj(scan.file, f)

    with open(photo_path, 'wb') as f:
        shutil.copyfileobj(photo.file, f)

    out_dir = os.path.join(OUT_DIR, task_id)

    try:
        result = run_pipeline(scan_path, photo_path, out_dir)
        return JSONResponse(result)
    except Exception as e:
        return JSONResponse({'error': str(e)}, status_code=500)