"""Thin wrapper around Ultralytics YOLO: person detection inside a region of a frame."""

import os
from functools import lru_cache
import cv2
from ultralytics import YOLO


def detect(x, y, w, h, frame, detection_threshold, rect_color, model_name = 'YOLOv9 Tiny'):
    """Detect persons inside the rectangle (x, y, w, h) of `frame`.

    Args:
        x, y, w, h: region of interest (e.g. the motion bounding box), in pixels.
        frame: BGR image.
        detection_threshold: minimum confidence for a detection to be kept.
        rect_color: BGR color of the boxes drawn on the frame.
        model_name: one of the keys of `models`.

    Returns:
        (people_found, frame): whether at least one person was found, and the
        frame with the person boxes drawn on it (in full-frame coordinates).
    """
    # Get class names
    model = load_model (model_name)
    class_names = model.names
    people_found = False
    bounded_rect = frame[y:y + h ,x :x + w, :]
    result = model (bounded_rect, save=False, verbose=False) ## Inference

    if len (result[0]): # If at least one object has been detected
        for i in range (len (result[0].boxes.xyxy)): # Iterate over the objects in a single image
            cls_idx = result[0].boxes.cls[i]
            cls_name = class_names[int (cls_idx)]
            if cls_name != 'person' or result[0].boxes.conf[i] < detection_threshold : continue
            people_found = True

            x1, y1, x2, y2 = map(int, result[0].boxes.xyxy[i].tolist())  # coordinates inside the cropped region
            frame = cv2.rectangle(frame, (x + x1, y + y1), (x + x2, y + y2), rect_color, 2)


    return people_found, frame



# Model weights, relative to this file. Missing official weights are downloaded by Ultralytics on first use.
MODELS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'models')
models = {'YOLOv9 Tiny': 'yolov9t.pt', 'YOLOv10 Nano' : 'yolov10n.pt', 'YOLOv10 Small' : 'yolov10s.pt', 'YOLOv10 Medium' : 'yolov10m.pt', 'YOLOv10 Big' : 'yolov10b.pt', 'YOLOv10 Large' : 'yolov10l.pt', 'YOLOv10 Extra Large' : 'yolov10x.pt'}

@lru_cache(maxsize=None)  # load each model once per process instead of on every frame
def load_model (model_name='YOLOv9 Tiny'):
    """Return the YOLO model called `model_name` (see `models`)."""
    return YOLO (os.path.join(MODELS_DIR, models[model_name]))
