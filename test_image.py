
from ultralytics import YOLO

# Load our pretrained model
model = YOLO("yolo26n.pt")

# Test using an online sample image
results = model.predict(
    source="https://ultralytics.com/images/bus.jpg",
    device=0,
    conf=0.35,
    save=True
)

print("Detection completed!")

for box in results[0].boxes:
    class_id = int(box.cls[0])
    confidence = float(box.conf[0])

    name = model.names[class_id]

    print(f"{name}: {confidence:.2%}")
