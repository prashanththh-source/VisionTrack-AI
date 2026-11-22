
import torch
from ultralytics import YOLO


class ObjectDetector:

    def __init__(self, model_path="yolo26n.pt"):

        self.device = 0 if torch.cuda.is_available() else "cpu"

        self.model = YOLO(model_path)

        print("Model loaded!")
        print("Device:", self.device)

    def detect(self, frame, confidence=0.35):

        results = self.model.predict(
            source=frame,
            device=self.device,
            conf=confidence,
            imgsz=640,
            verbose=False
        )

        return results[0]

    def get_detections(self, result):

        detections = []

        for box in result.boxes:

            class_id = int(box.cls[0])

            confidence = float(box.conf[0])

            name = self.model.names[class_id]

            coordinates = box.xyxy[0].tolist()

            detections.append({
                "name": name,
                "confidence": confidence,
                "coordinates": coordinates
            })

        return detections
