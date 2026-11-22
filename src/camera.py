
import cv2


class Camera:

    def __init__(
        self,
        camera_index=0,
        width=640,
        height=480
    ):

        self.camera = cv2.VideoCapture(camera_index)

        if not self.camera.isOpened():
            raise RuntimeError("Unable to access webcam")

        self.camera.set(
            cv2.CAP_PROP_FRAME_WIDTH,
            width
        )

        self.camera.set(
            cv2.CAP_PROP_FRAME_HEIGHT,
            height
        )

        print("Camera initialized!")

    def read_frame(self):

        success, frame = self.camera.read()

        if not success:
            return None

        return frame

    def release(self):

        self.camera.release()
