from ultralytics import YOLO
import time
import os

model_name = "yolo11m"
data_path = "data"
epochs = 26
batch = 30

model_path = "models/v11/yolo11m.pt"

model = YOLO(model_path)  # load a pretrained model (recommended for training)

print("-"*10, " НАЧАЛО ОБУЧЕНИЯ ", "-"*10)

start_time = time.time()

results = model.train(data=os.path.join(data_path, "data.yaml"), batch=batch, epochs=epochs, imgsz=416, name=f"{model_name}_train", device='cuda')

end_time = time.time()
train_duration = end_time - start_time

output_dir = "trained"
os.makedirs(output_dir, exist_ok=True)
model.save(os.path.join(output_dir, f"{model_name}_detect.pt"))
print("Модель сохранена")

print("-"*10, " ВАЛИДАЦИЯ ", "-"*10)
start_time = end_time

metrics = model.val(epochs=epochs, name=f"{model_name}_val")

end_time = time.time()
val_duration = end_time - start_time

print("-"*10, " ПРЕДСКАЗАНИЯ ", "-"*10)

start_time = end_time

results = model.predict(source=os.path.join(data_path, "test", "images"),
                        epochs=epochs,
                        conf=0.45,
                        show_labels=True,
                        show_boxes=True,
                        show_conf=True,
                        save=True,
                        verbose=False,
                        name=f"{model_name}_test")

end_time = time.time()
predict_duration = end_time - start_time

print("-"*10)
print(f"Обучение (сек):     {train_duration:.2f}")
print(f"Валидация (сек):    {val_duration:.2f}")
print(f"Предсказание (сек): {predict_duration:.2f}")
