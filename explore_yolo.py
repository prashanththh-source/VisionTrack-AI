
from ultralytics import YOLO

# Load pretrained model
model = YOLO("yolo26n.pt")

# Perform prediction
results = model.predict(
    source="https://ultralytics.com/images/bus.jpg",
    device=0,
    conf=0.35
)

# Access first image results
result = results[0]

print("\nDetected objects:")

for box in result.boxes:

    # Class information
    class_id = int(box.cls[0])
    class_name = model.names[class_id]

    # Confidence
    confidence = float(box.conf[0])

    # Bounding box coordinates
    coordinates = box.xyxy[0].tolist()

    print("\nObject:", class_name)
    print("Confidence:", round(confidence * 100, 2), "%")
    print("Coordinates:", coordinates)
