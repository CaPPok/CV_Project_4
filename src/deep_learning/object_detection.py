import cv2
import numpy as np
from pathlib import Path
from ultralytics import YOLO
from config.config import BEST_MODEL_PATH


_model = None
def get_model():
    global _model
    if _model is None:
        assert Path(BEST_MODEL_PATH).exists(), f"Model not found: {BEST_MODEL_PATH}"
        _model = YOLO(str(BEST_MODEL_PATH))
        print(f"Model loaded: {BEST_MODEL_PATH}")
    return _model

CLASS_COLORS = {
    0: (0, 255, 0),    # car
    1: (255, 165, 0),  # mortorbike
    2: (0, 0, 255),    # truck
    3: (255, 255, 0),  # bus
}

CLASS_NAMES = {
    0: 'car',
    1: 'motorbike',
    2: 'truck',
    3: 'bus',
}

def detect_objects(frame, conf_threshold=0.25):
    model = get_model()
    results = model(frame, conf = conf_threshold, device=0, verbose=False)[0]
    
    result_frame = np.copy(frame)
    detections = []

    for box in results.boxes:
        class_id = int(box.cls)
        conf = float(box.conf)
        x1, y1, x2, y2 = map(int, box.xyxy[0])

        color = CLASS_COLORS.get(class_id, (255, 255, 255))
        label = f"{CLASS_NAMES.get(class_id, 'unknown')} {conf:.2f}"

        # Draw bounding box
        cv2.rectangle(result_frame, (x1, y1), (x2, y2), color, 2)

        # Draw label background
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(result_frame, (x1, y1 - th - 6), (x1 + tw + 4, y1), color, -1)
        cv2.putText(result_frame, label, (x1 + 2, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)

        detections.append({
            'class_id': class_id,
            'class_name': CLASS_NAMES.get(class_id, 'unknown'),
            'conf': conf,
            'bbox': (x1, y1, x2, y2)
        })
    
    return result_frame, detections