import os
import uuid
import json
from datetime import datetime
from pathlib import Path
import python_multipart

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, UploadFile, Request, HTTPException
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from PIL import Image
import io
from ultralytics import YOLO


app = FastAPI(title="Анализатор мазка крови", version="1.0")


Path("static").mkdir(exist_ok=True)
Path("static/uploads").mkdir(exist_ok=True)
Path("static/css").mkdir(exist_ok=True)
Path("templates").mkdir(exist_ok=True)


app.mount("/static", StaticFiles(directory="static"), name="static")
templates = Jinja2Templates(directory="templates")


MODEL_PATH = "trained/yolo11m_detect.pt"
model = None
try:
    model = YOLO(MODEL_PATH)
    print(f"Модель загружена: {MODEL_PATH}")
    print(f"Классы модели: {model.names}")
except Exception as e:
    print(f"Ошибка загрузки модели: {e}")
    model = None


CLASS_COLORS = {
    0: {"name": "rbc", "color": (255, 0, 0), "display": "Тромбоциты", "description": "Кровяные пластинки"},
    1: {"name": "wbc", "color": (235, 220, 10), "display": "Эритроциты", "description": "Красные кровяные тельца"},
    2: {"name": "platelet", "color": (240, 240, 240), "display": "Лейкоциты", "description": "Белые кровяные тельца"},
}


def analyze_with_yolo(image_data: bytes, confidence: float = 0.25, magnification = 1000) -> dict:
    """
    Анализирует изображение с помощью YOLO
    """
    img = Image.open(io.BytesIO(image_data)).convert('RGB')
    img_array = np.array(img)

    # Конвертируем RGB в BGR для OpenCV
    img_bgr = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
    original_height, original_width = img_bgr.shape[:2]

    results = model.predict(
        source=img_bgr,
        conf=confidence,
        save=False,  # Не сохраняем автоматически
        save_txt=False,  # Не сохраняем текстовые файлы
        show=False,  # Не показываем окно
        verbose=False  # Не выводим подробности
    )

    result = results[0]

    annotated_img = result.plot(
        line_width=2,
        font_size=0.7,
        conf=True,
        labels=True
    )

    cell_counts = {class_id: 0 for class_id in CLASS_COLORS.keys()}
    detections = []

    if result.boxes is not None:
        boxes = result.boxes.cpu().numpy()

        for i, box in enumerate(boxes):
            class_id = int(box.cls[0])
            confidence = float(box.conf[0])
            x1, y1, x2, y2 = box.xyxy[0].astype(int)

            if class_id in cell_counts:
                cell_counts[class_id] += 1

            detections.append({
                "id": i + 1,
                "class_id": class_id,
                "class_name": CLASS_COLORS.get(class_id, {}).get("name", f"class_{class_id}"),
                "confidence": round(confidence, 3),
                "bbox": [int(x1), int(y1), int(x2), int(y2)],
                "area": int((x2 - x1) * (y2 - y1)),
                "center_x": int((x1 + x2) / 2),
                "center_y": int((y1 + y2) / 2)
            })

    total_cells = sum(cell_counts.values())

    # Допустим: изображение 1000x1000 пикселей = 1 мм² при 1000x увеличении
    pixel_area = original_height * original_width
    area_mm2 = pixel_area / (magnification*magnification)

    concentrations = {}
    for class_id, count in cell_counts.items():
        if area_mm2 > 0:
            # Примерные коэффициенты для пересчета
            if CLASS_COLORS.get(class_id, {}).get("name") == "rbc":
                concentrations[class_id] = round(count / area_mm2 * 1000, 2) # 1000 потому что измеряется в миллионах клеток на мкл
            elif CLASS_COLORS.get(class_id, {}).get("name") == "wbc":
                concentrations[class_id] = round(count / area_mm2, 2)  # измеряется в тысячах клеток на мкл
            elif CLASS_COLORS.get(class_id, {}).get("name") == "platelet":
                concentrations[class_id] = round(count / area_mm2 * 100, 2)  # измеряется в тысячах клеток на мкл
            else:
                concentrations[class_id] = round(count / area_mm2, 2)
        else:
            concentrations[class_id] = 0

    return {
        "original_image": img_bgr,
        "annotated_image": annotated_img,
        "original_size": (original_width, original_height),
        "cell_counts": cell_counts,
        "total_cells": total_cells,
        "concentrations": concentrations,
        "detections": detections,
        "processing_time": result.speed.get("inference", 0),
        "class_names": {k: v["display"] for k, v in CLASS_COLORS.items()}
    }


@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    """Главная страница загрузки изображения"""
    return templates.TemplateResponse("index.html", {
        "request": request,
        "model_loaded": model is not None,
        "model_path": MODEL_PATH if model else "Не загружена",
        "classes": CLASS_COLORS
    })


@app.post("/analyze", response_class=HTMLResponse)
async def analyze_image(
        request: Request,
        image: UploadFile = File(...),
        confidence: float = Form(0.25),
        magnification: int = Form(1000)
):
    """Обработка загрузки и анализ изображения"""

    if model is None:
        return templates.TemplateResponse("index.html", {
            "request": request,
            "error": "Модель не загружена. Проверьте путь к модели.",
            "model_loaded": False
        })

    allowed_extensions = {'.jpg', '.jpeg', '.png', '.tiff', '.bmp'}
    file_ext = os.path.splitext(image.filename)[1].lower()

    if file_ext not in allowed_extensions:
        return templates.TemplateResponse("index.html", {
            "request": request,
            "error": f"Неподдерживаемый формат файла. Разрешены: {', '.join(allowed_extensions)}",
            "model_loaded": True
        })

    try:
        # Генерируем уникальный ID для анализа
        session_id = str(uuid.uuid4())[:8]

        contents = await image.read()

        analysis_result = analyze_with_yolo(contents, confidence, magnification)

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        session_dir = Path(f"static/uploads/{session_id}")
        session_dir.mkdir(parents=True, exist_ok=True)

        original_filename = f"original_{timestamp}{file_ext}"
        original_path = session_dir / original_filename
        cv2.imwrite(str(original_path), analysis_result["original_image"])

        annotated_filename = f"annotated_{timestamp}{file_ext}"
        annotated_path = session_dir / annotated_filename
        cv2.imwrite(str(annotated_path), analysis_result["annotated_image"])

        cell_counts_display = {}
        for class_id, count in analysis_result["cell_counts"].items():
            class_info = CLASS_COLORS.get(class_id, {"display": f"Класс {class_id}"})
            cell_counts_display[class_info["display"]] = count

        results_data = {
            "session_id": session_id,
            "timestamp": timestamp,
            "original_filename": image.filename,
            "original_path": f"/static/uploads/{session_id}/{original_filename}",
            "annotated_path": f"/static/uploads/{session_id}/{annotated_filename}",
            "analysis": {
                "cell_counts": analysis_result["cell_counts"],
                "cell_counts_display": cell_counts_display,
                "total_cells": analysis_result["total_cells"],
                "concentrations": analysis_result["concentrations"],
                "original_size": analysis_result["original_size"],
                "processing_time_ms": round(analysis_result["processing_time"], 2),
                "confidence_threshold": confidence,
                "magnification": magnification,
                "detections_count": len(analysis_result["detections"])
            },
            "detections": analysis_result["detections"]
        }

        json_path = session_dir / "results.json"
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(results_data, f, indent=2, ensure_ascii=False)

        return RedirectResponse(
            url=f"/results/{session_id}",
            status_code=303
        )

    except Exception as e:
        print(f"Ошибка при обработке: {e}")
        return templates.TemplateResponse("index.html", {
            "request": request,
            "error": f"Ошибка обработки изображения: {str(e)}",
            "model_loaded": True
        })


@app.get("/results/{session_id}", response_class=HTMLResponse)
async def show_results(request: Request, session_id: str):
    """Страница с результатами анализа"""

    session_dir = Path(f"static/uploads/{session_id}")
    json_path = session_dir / "results.json"

    if not json_path.exists():
        return templates.TemplateResponse("error.html", {
            "request": request,
            "error": "Результаты не найдены или устарели"
        })

    with open(json_path, "r", encoding="utf-8") as f:
        results_data = json.load(f)

    cell_counts = results_data["analysis"]["cell_counts_display"]
    cell_concentrarions = results_data["analysis"]["concentrations"]

    original_exists = Path(results_data["original_path"].lstrip("/")).exists()
    annotated_exists = Path(results_data["annotated_path"].lstrip("/")).exists()

    context = {
        "request": request,
        "session_id": session_id,
        "original_filename": results_data["original_filename"],
        "original_path": results_data["original_path"] if original_exists else None,
        "annotated_path": results_data["annotated_path"] if annotated_exists else None,
        "cell_counts": cell_counts,
        "cell_concentrarions": cell_concentrarions,
        "total_cells": results_data["analysis"]["total_cells"],
        "processing_time": results_data["analysis"]["processing_time_ms"],
        "confidence_threshold": results_data["analysis"]["confidence_threshold"],
        "magnification": results_data["analysis"]["magnification"],
        "image_size": f"{results_data['analysis']['original_size'][0]}x{results_data['analysis']['original_size'][1]}",
        "detections_count": results_data["analysis"]["detections_count"],
        "timestamp": results_data["timestamp"],
        "class_info": CLASS_COLORS
    }

    return templates.TemplateResponse("results.html", context)


@app.get("/api/analyze/{session_id}")
async def get_results_api(session_id: str):
    """API endpoint для получения результатов в JSON формате"""

    json_path = Path(f"static/uploads/{session_id}/results.json")

    if not json_path.exists():
        raise HTTPException(status_code=404, detail="Results not found")

    with open(json_path, "r", encoding="utf-8") as f:
        results_data = json.load(f)

    return results_data


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
