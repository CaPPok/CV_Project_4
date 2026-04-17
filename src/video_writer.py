from pathlib import Path

import cv2


class CustomVideoWriter:
    def __init__(self, output_path, fps, width, height, is_color=True):
        """
        - output_path: Đường dẫn lưu file
        - fps: Tốc độ khung hình của video đầu ra
        - is_color: True nếu là ảnh màu (BGR), False nếu là ảnh xám (Grayscale)
        """
        self.output_path = Path(output_path)
        self.output_path.parent.mkdir(parents=True, exist_ok=True)

        self.fps = float(fps)
        self.frame_size = (int(width), int(height))
        self.is_color = is_color
        self.frames_written = 0

        if self.fps <= 0:
            raise ValueError(f"Invalid FPS for output video: {self.fps}")

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        self.out = cv2.VideoWriter(
            str(self.output_path),
            fourcc,
            self.fps,
            self.frame_size,
            is_color,
        )
        if not self.out.isOpened():
            raise RuntimeError(f"Can not open video writer for {self.output_path}")

        if not self.out.isOpened():
            raise RuntimeError(f"VideoWriter failed to open: {output_path}")

    def write(self, frame):
        if frame is None:
            raise ValueError(f"Can not write an empty frame to {self.output_path}")

        height, width = frame.shape[:2]
        if (width, height) != self.frame_size:
            raise ValueError(
                f"Frame size mismatch for {self.output_path}: "
                f"expected {self.frame_size}, got {(width, height)}"
            )

        self.out.write(frame)
        self.frames_written += 1

    def release(self):
        self.out.release()
