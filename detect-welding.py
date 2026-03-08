from ultralytics import YOLO
import cv2

model = YOLO('best_float16.tflite') 

# 2. Lựa chọn nguồn đầu vào:s
# source = 'video.mp4'  # Để chạy trên file video
source = 0             # Để chạy trực tiếp từ Webcam

results = model.predict(source=source, show=True, conf=0.5)
