from ultralytics import YOLO
import cv2
import numpy as np

# Load model ONNX
model = YOLO('best_new.pt')

# Đường dẫn ảnh
image_path = 'dual_box.png'

# Thực hiện detection (tăng confidence threshold để loại bỏ false positives)
results = model.predict(source=image_path, conf=0.4, save=False)

# Xử lý kết quả
for result in results:
    print("=" * 60)
    print("DETECTION RESULTS - WELD WIDTH MEASUREMENT (ONNX Model)")
    print("=" * 60)

    # Kiểm tra OBB results
    if hasattr(result, 'obb') and result.obb is not None and len(result.obb) > 0:
        print(f"Found {len(result.obb)} OBB detections:")
        for i, obb in enumerate(result.obb):
            conf = float(obb.conf[0])
            cls_id = int(obb.cls[0])

            # Lấy thông tin OBB
            cx, cy, w, h, angle = obb.xywhr[0].cpu().numpy()
            pts = obb.xyxyxyxy[0].cpu().numpy().reshape(4, 2)

            # Tính độ rộng mối hàn (chiều nhỏ hơn của box)
            weld_width = min(w, h)

            print(f"  Detection {i+1}:")
            print(f"    Class ID: {cls_id}")
            print(f"    Confidence: {conf:.3f}")
            print(f"    Center: ({cx:.1f}, {cy:.1f})")
            print(f"    Size: {w:.1f} x {h:.1f} pixels")
            print(f"    Angle: {angle:.1f} degrees")
            print(f"    Weld Width: {weld_width:.1f} pixels")
            print()

    # Kiểm tra axis-aligned boxes (fallback)
    elif hasattr(result, 'boxes') and result.boxes is not None and len(result.boxes) > 0:
        print(f"Found {len(result.boxes)} axis-aligned detections:")
        for i, box in enumerate(result.boxes):
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            conf = float(box.conf[0])
            cls_id = int(box.cls[0])

            # Tính độ rộng (chiều nhỏ hơn)
            width = x2 - x1
            height = y2 - y1
            weld_width = min(width, height)

            print(f"  Detection {i+1}:")
            print(f"    Class ID: {cls_id}")
            print(f"    Confidence: {conf:.3f}")
            print(f"    Box: ({x1}, {y1}) -> ({x2}, {y2})")
            print(f"    Size: {width} x {height} pixels")
            print(f"    Weld Width: {weld_width} pixels")
            print()

    else:
        print("No detections found.")

    print("=" * 60)

    # Hiển thị ảnh với thông tin độ rộng
    img = result.orig_img.copy()

    # Vẽ OBB nếu có
    if hasattr(result, 'obb') and result.obb is not None:
        for obb in result.obb:
            pts = obb.xyxyxyxy[0].cpu().numpy().reshape(4, 2).astype(np.int32)
            cx, cy, w, h, angle = obb.xywhr[0].cpu().numpy()
            weld_width = min(w, h)

            # Vẽ OBB
            cv2.polylines(img, [pts], True, (0, 255, 0), 2)

            # Vẽ tâm
            cv2.circle(img, (int(cx), int(cy)), 5, (0, 255, 255), -1)

            # Hiển thị độ rộng mối hàn
            label = f"Width: {weld_width:.1f}px"
            cv2.putText(img, label, (int(cx), int(cy) - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    # Vẽ axis-aligned boxes nếu có
    if hasattr(result, 'boxes') and result.boxes is not None:
        for box in result.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            width = x2 - x1
            height = y2 - y1
            weld_width = min(width, height)

            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 255), 2)

            label = f"Width: {weld_width}px"
            cv2.putText(img, label, (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

    cv2.imshow('Weld Width Measurement (ONNX)', img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
    cv2.imshow("Weld Quality Monitoring", img)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cv2.destroyAllWindows()