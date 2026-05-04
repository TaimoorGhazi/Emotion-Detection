from pathlib import Path
import cv2


class VideoProcessor:
    def extract_frames(
        self,
        video_path: Path,
        output_dir: Path,
        sampling_fps: float,
        max_frames: int,
    ) -> tuple[list[Path], float, float]:
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise ValueError("Unable to open uploaded video")

        source_fps = cap.get(cv2.CAP_PROP_FPS)
        source_fps = source_fps if source_fps and source_fps > 0 else 25.0

        interval = max(int(round(source_fps / sampling_fps)), 1)

        frame_paths: list[Path] = []
        frame_idx = 0
        saved_idx = 0

        while cap.isOpened() and saved_idx < max_frames:
            ok, frame = cap.read()
            if not ok:
                break

            if frame_idx % interval == 0:
                frame_path = output_dir / f"frame_{saved_idx:05d}.jpg"
                cv2.imwrite(str(frame_path), frame)
                frame_paths.append(frame_path)
                saved_idx += 1

            frame_idx += 1

        cap.release()
        effective_fps = source_fps / interval
        return frame_paths, source_fps, effective_fps
