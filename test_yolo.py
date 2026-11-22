
from ultralytics import YOLO
import torch
import numpy as np

print("Loading YOLO26 Nano...")

# Load pretrained object detection model
model = YOLO("yolo26n.pt")

print("Model loaded successfully!")

# Create a blank test image
image = np.zeros((640, 640, 3), dtype=np.uint8)

# Perform inference using NVIDIA GPU
results = model.predict(
    source=image,
    device=0,
    conf=0.35,
    verbose=True
)

print("\nYOLO inference completed!")
print("GPU:", torch.cuda.get_device_name(0))
print("Detections:", len(results[0].boxes))
