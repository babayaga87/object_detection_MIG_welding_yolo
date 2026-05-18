from ultralytics import YOLO
import cv2

# --- CẤU HÌNH NGƯỠNG ĐO (Thay đổi theo yêu cầu kỹ thuật của bạn) ---
WIDTH_MIN = 50   # Độ rộng tối thiểu (pixel)
WIDTH_MAX = 150  # Độ rộng tối đa (pixel)
CONF_THRESHOLD = 0.5

# 1. Load model
model = YOLO('best.onnx') 

# 2. Nguồn đầu vào
source = 0 

results = model.predict(source=source, show=False, conf=CONF_THRESHOLD, stream=True)

for r in results:
    img = r.orig_img
    
    for box in r.boxes:
        # Lấy tọa độ và kích thước
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        w = x2 - x1
        h = y2 - y1
        
        # --- LOGIC KIỂM TRA TRẠNG THÁI ---
        # Kiểm tra nếu độ rộng nằm trong khoảng cho phép
        if WIDTH_MIN <= w <= WIDTH_MAX:
            status = "OK"
            color = (0, 255, 0)      # Xanh lá: Đạt chuẩn
        else:
            status = "NG (Out of Range)"
            color = (0, 0, 255)      # Đỏ: Cảnh báo
            
        thickness = 2

        # 3. Vẽ Bounding Box theo trạng thái
        cv2.rectangle(img, (x1, y1), (x2, y2), color, thickness)

        # 4. Hiển thị thông số Width & Height trên 2 cạnh
        # Cạnh trên (Width)
        cv2.line(img, (x1, y1 - 15), (x2, y1 - 15), color, 1)
        cv2.putText(img, f"W: {w}px", (x1, y1 - 25), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

        # Cạnh trái (Height)
        cv2.line(img, (x1 - 15, y1), (x1 - 15, y2), color, 1)
        cv2.putText(img, f"H: {h}px", (x1 - 65, y1 + (h//2)), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

        # 5. HIỂN THỊ TRẠNG THÁI (Status Tag)
        # Vẽ một khung nền cho chữ Status để dễ nhìn
        label_size, _ = cv2.getTextSize(status, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
        cv2.rectangle(img, (x1, y1 - 60), (x1 + label_size[0], y1 - 40), color, -1) # Khung đặc
        cv2.putText(img, status, (x1, y1 - 45), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    # Hiển thị kết quả cuối cùng
    cv2.imshow("Weld Quality Monitoring", img)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cv2.destroyAllWindows()