from __future__ import annotations

import argparse
import os
from typing import List, Tuple

import cv2
import numpy as np
from ultralytics import YOLO


def draw_detection(frame: np.ndarray, bbox: Tuple[int, int, int, int], label: str, color: Tuple[int, int, int]) -> None:
    x1, y1, x2, y2 = bbox
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    text_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
    text_w, text_h = text_size
    cv2.rectangle(frame, (x1, max(y1 - text_h - 12, 0)), (x1 + text_w + 8, y1), color, -1)
    cv2.putText(frame, label, (x1 + 4, max(y1 - 6, text_h + 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)


def extract_boxes(result) -> List[Tuple[Tuple[int, int, int, int], float, str, Tuple[int, int, int]]]:
    detections = []
    if hasattr(result, 'obb') and result.obb is not None and len(result.obb) > 0:
        for obb in result.obb:
            pts = obb.xyxyxyxy[0].cpu().numpy().reshape(4, 2).astype(int)
            x1, y1 = int(np.min(pts[:, 0])), int(np.min(pts[:, 1]))
            x2, y2 = int(np.max(pts[:, 0])), int(np.max(pts[:, 1]))
            conf = float(obb.conf[0]) if hasattr(obb, 'conf') else 0.0
            detections.append(((x1, y1, x2, y2), conf, 'Weld', (0, 255, 0)))
    elif hasattr(result, 'boxes') and result.boxes is not None and len(result.boxes) > 0:
        for box in result.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0].cpu().numpy())
            conf = float(box.conf[0]) if hasattr(box, 'conf') else 0.0
            detections.append(((x1, y1, x2, y2), conf, 'Weld', (0, 255, 0)))
    return detections


def main() -> None:
    parser = argparse.ArgumentParser(description='Detect welds in a video using best_new.pt and write a result video.')
    parser.add_argument('--source', type=str, default='ScreenRecording_03-02-2026 21-41-07_1.mp4', help='Input video path')
    parser.add_argument('--model', type=str, default='best_new.pt', help='YOLO model file path')
    parser.add_argument('--output', type=str, default='best_new_weld_detection.mp4', help='Output video path')
    parser.add_argument('--conf', type=float, default=0.25, help='Confidence threshold')
    parser.add_argument('--max-dim', type=int, default=640, help='Max width or height for output video; smaller size reduces output image size')
    parser.add_argument('--window-width', type=int, default=960, help='Width of the display window')
    parser.add_argument('--window-height', type=int, default=540, help='Height of the display window')
    args = parser.parse_args()

    if not os.path.exists(args.source):
        raise FileNotFoundError(f'Không tìm thấy video: {args.source}')
    if not os.path.exists(args.model):
        raise FileNotFoundError(f'Không tìm thấy model: {args.model}')

    model = YOLO(args.model)
    cap = cv2.VideoCapture(args.source)
    if not cap.isOpened():
        raise RuntimeError(f'Không thể mở video: {args.source}')

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()

    scale = 1.0
    if args.max_dim > 0 and max(width, height) > args.max_dim:
        scale = args.max_dim / max(width, height)

    out_width = int(width * scale)
    out_height = int(height * scale)

    writer = cv2.VideoWriter(
        args.output,
        cv2.VideoWriter_fourcc(*'mp4v'),
        fps,
        (out_width, out_height),
    )

    window_name = 'Weld Detection with best_new.pt'
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, args.window_width, args.window_height)

    results = model.predict(source=args.source, conf=args.conf, stream=True, verbose=False)
    frame_id = 0

    for result in results:
        frame_id += 1
        frame = result.orig_img.copy()
        detections = extract_boxes(result)

        for bbox, conf, cls_name, color in detections:
            x1, y1, x2, y2 = bbox
            label = f'{cls_name} {conf:.2f}'
            draw_detection(frame, bbox, label, color)
            cv2.putText(frame, f'W:{x2-x1} H:{y2-y1}', (x1, y2 + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        cv2.putText(frame, f'Frame: {frame_id}', (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

        if scale != 1.0:
            frame = cv2.resize(frame, (out_width, out_height), interpolation=cv2.INTER_AREA)

        writer.write(frame)
        cv2.imshow(window_name, frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    writer.release()
    cv2.destroyAllWindows()
    print(f'✅ Đã lưu video kết quả: {args.output}')


if __name__ == '__main__':
    main()
