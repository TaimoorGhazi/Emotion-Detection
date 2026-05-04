from pathlib import Path
import cv2


class FramePreprocessor:
    def __init__(self) -> None:
        self.face_detector = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )

    def _crop_largest_face(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.face_detector.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)
        if len(faces) == 0:
            return frame

        x, y, w, h = max(faces, key=lambda box: box[2] * box[3])
        return frame[y : y + h, x : x + w]

    def preprocess(self, frame_paths: list[Path]) -> list[Path]:
        processed: list[Path] = []
        for frame_path in frame_paths:
            frame = cv2.imread(str(frame_path))
            if frame is None:
                continue

            frame = self._crop_largest_face(frame)
            frame = cv2.resize(frame, (640, 360), interpolation=cv2.INTER_AREA)
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            gray = cv2.equalizeHist(gray)
            frame = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

            cv2.imwrite(str(frame_path), frame)
            processed.append(frame_path)

        return processed
