
import cv2

# Create a blank image
image = cv2.imread("runs/detect/predict/bus.jpg")

if image is None:
    print("Image not found!")
    exit()

# Convert BGR to RGB
rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

print("Original shape:", image.shape)
print("Converted shape:", rgb_image.shape)

cv2.imshow("Original BGR", image)
cv2.imshow("Converted RGB", rgb_image)

cv2.waitKey(0)
cv2.destroyAllWindows()
