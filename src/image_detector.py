from ultralytics import YOLO

# Load pretrained model
model = YOLO("yolo26n.pt")

# Choose an image
image_path = "https://ultralytics.com/images/bus.jpg"

# Set confidence threshold
confidence_threshold = 0.50

# Perform detection
results = model.predict(
    source=image_path,
    device=0,
    conf=confidence_threshold,
    save=True
)

# Extract results
result = results[0]

print("\nOBJECT DETECTION RESULTS")

for box in result.boxes:

    class_id = int(box.cls[0])
    object_name = model.names[class_id]

    confidence = float(box.conf[0])

    print(f"{object_name}: {confidence:.2%}")

print("\nTotal objects detected:", len(result.boxes))
