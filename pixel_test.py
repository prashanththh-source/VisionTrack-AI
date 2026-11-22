
import cv2

camera = cv2.VideoCapture(0)

success, frame = camera.read()

if success:

    # Access pixel at row 100, column 100
    pixel = frame[100, 100]

    print("Pixel BGR values:", pixel)

    blue, green, red = pixel

    print("Blue:", blue)
    print("Green:", green)
    print("Red:", red)

camera.release()
