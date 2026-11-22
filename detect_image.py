
import cv2

from src.detector import ObjectDetector


# Initialize detector
detector = ObjectDetector()

# Read image
image = cv2.imread("runs/detect/predict/bus.jpg")

if image is None:
    print("Image not found!")
    exit()

# Run detection
result = detector.detect(image)

# Display detection information
detector.display_results(result)

# Draw bounding boxes
output = result.plot()

# Show result
cv2.imshow("VisionTrack AI - Detection", output)

cv2.waitKey(0)
cv2.destroyAllWindows()
