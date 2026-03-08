from ultralytics import YOLO

model = YOLO('best.pt')

model.export(format='tflite')

model.export(format='tflite', half=True)

print("Đã convert xong tất cả các biến thể!")