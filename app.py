from fastapi import FastAPI, File, UploadFile, Request
from fastapi.templating import Jinja2Templates
from fastapi.staticfiles import StaticFiles
from fastapi.responses import RedirectResponse
from ultralytics import YOLO
import cv2
import numpy as np
import os
from PIL import Image
import io
import shutil
import json

app = FastAPI(title="Анализатор мазка крови")

model = YOLO("trained/yolo11n_detect.pt")

# Настройка шаблонов и статических файлов
templates = Jinja2Templates(directory="templates")
app.mount("/static", StaticFiles(directory="static"), name="static")


@app.get("/")
async def home(request: Request):
    return templates.TemplateResponse("index.html", {
        "request": request,
    })


@app.post("/upload")
async def predict(request: Request, image: UploadFile = File(...)):
    if model is None:
        return {
            "error": "Модель не загружена. Сначала обучите модель."
        }

    try:
        contents = await image.read()
        img = Image.open(io.BytesIO(contents)).convert('RGB')
        img = img.resize((416, 416))
        prediction = model.predict(img, conf=0.5, save=True, save_txt=True, save_conf=True, show=False, project="static", name=image.filename[:-4])
        uploads_dir = "static/uploads"
        os.makedirs(uploads_dir, exist_ok=True)
        img_path = f"{uploads_dir}/{image.filename}"
        img.save(img_path)
        return {"result": "УРА ПОБЕДА"}
    except Exception as e:
        return {
            "error": f"Ошибка обработки изображения: {str(e)}"
        }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
