from ultralytics import YOLO
import cv2
import numpy as np

model = YOLO('best.pt')

image_path = 'Screenshot 2026-05-05 230403.png'

results = model.predict(source=image_path, conf=0.35, save=False)

for result in results:
    print("=" * 60)
    print("DETECTION RESULTS - WELD WIDTH MEASUREMENT")
    print("=" * 60)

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

    img = result.orig_img.copy()

    if hasattr(result, 'obb') and result.obb is not None:
        for obb in result.obb:
            pts = obb.xyxyxyxy[0].cpu().numpy().reshape(4, 2).astype(np.int32)
            cx, cy, w, h, angle = obb.xywhr[0].cpu().numpy()
            weld_width = min(w, h)

            cv2.polylines(img, [pts], True, (0, 255, 0), 2)

            cv2.circle(img, (int(cx), int(cy)), 5, (0, 255, 255), -1)

            label = f"Width: {weld_width:.1f}px"
            cv2.putText(img, label, (int(cx), int(cy) - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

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

    cv2.imshow('Weld Width Measurement', img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

# Load mô hình YOLO
model = YOLO('best.pt')

# Đường dẫn tới ảnh cần detect
image_path = 'dual_box.png'

# Thực hiện detection
results = model.predict(source=image_path, conf=0.5, save=False)

# Xử lý kết quả
for result in results:
    img = result.orig_img.copy()
    img_debug = img.copy()
    
    print("=" * 60)
    print("DETECTION RESULT WITH CONTOUR-BASED ROTATED BOX")
    print("=" * 60)
    
    # Lặp qua từng bounding box được phát hiện
    for idx, box in enumerate(result.boxes):
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        conf = float(box.conf[0])
        cls_id = int(box.cls[0])
        
        print(f"\nVật thể #{idx + 1}:")
        print(f"  - Axis-aligned box: ({x1}, {y1}) -> ({x2}, {y2})")
        print(f"  - Độ tin cậy: {conf:.2f}")
        print(f"  - Class ID: {cls_id}")
        
        # Crop vùng ảnh từ bounding box
        img_crop = img[y1:y2, x1:x2].copy()
        
        if img_crop.size == 0:
            print("  - ⚠️ Vùng crop trống, bỏ qua")
            continue
        
        # Tìm rotated box bằng contour detection
        rect = find_rotated_box(img_crop)
        
        if rect is not None:
            (cx_crop, cy_crop), (w, h), angle = rect
            
            # Chuyển tọa độ từ crop space sang ảnh gốc
            cx_orig = cx_crop + x1
            cy_orig = cy_crop + y1
            
            print(f"  - Rotated box: Tâm ({cx_orig:.1f}, {cy_orig:.1f})")
            print(f"  - Kích thước: {w:.1f} x {h:.1f}")
            print(f"  - Góc xoay: {angle:.1f}°")
            
            # Tạo rotated rectangle
            rect_orig = ((cx_orig, cy_orig), (w, h), angle)
            box_points = cv2.boxPoints(rect_orig)
            box_points = np.intp(box_points)
            
            # Vẽ rotated box (xanh lá - kết quả chính)
            cv2.polylines(img, [box_points], True, (0, 255, 0), 3)
            
            # Vẽ những points của box
            for pt in box_points:
                cv2.circle(img, tuple(pt), 4, (0, 255, 0), -1)
            
            # Vẽ tâm
            cv2.circle(img, (int(cx_orig), int(cy_orig)), 5, (0, 255, 255), -1)
            
        else:
            print("  - ⚠️ Không tìm được contour, dùng axis-aligned box")
            # Vẽ axis-aligned box nếu không tìm được contour
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 255), 2)
        
        # Vẽ axis-aligned box gốc để tham khảo (màu đỏ mờ)
        cv2.rectangle(img_debug, (x1, y1), (x2, y2), (0, 0, 255), 1)
        
        # Vẽ label
        label = f"Conf: {conf:.2f}"
        cv2.putText(img, label, (x1, y1 - 10), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    
    print("\n" + "=" * 60)
    

    cv2.imshow('Contour-Based Rotated Detection', img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
    
    cv2.imwrite('result_dual_box_rotated.png', img)
    print("✅ Ảnh kết quả đã được lưu: result_dual_box_rotated.png\n")
