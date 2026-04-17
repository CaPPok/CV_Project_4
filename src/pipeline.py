import argparse
import math
import sys
import time
from pathlib import Path

import cv2

SRC_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SRC_DIR.parent

for required_path in [str(PROJECT_ROOT), str(SRC_DIR)]:
    if required_path in sys.path:
        sys.path.remove(required_path)

sys.path.insert(0, str(SRC_DIR))
sys.path.insert(1, str(PROJECT_ROOT))

from config import CLASSIC_TRACKING_DIR, DEFAULT_VIDEO_INPUT, PROCESSED_DATA_DIR
from lane_detection import build_lane_output_paths, run_fullflow
from classic_cv.object_detection import run_tracking
from preprocessing import preprocess_frame
from video_writer import CustomVideoWriter


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run the full traffic-scene pipeline: preprocessing, lane detection, and object tracking."
    )
    parser.add_argument(
        "--input",
        default=str(DEFAULT_VIDEO_INPUT),
        help="Path to the input video.",
    )
    parser.add_argument(
        "--preview-preprocessing",
        action="store_true",
        help="Show preprocessing windows while exporting intermediate videos.",
    )
    parser.add_argument(
        "--preview-tracking",
        action="store_true",
        help="Show the classic-tracking preview window during the final stage.",
    )
    parser.add_argument(
        "--progress-every",
        type=int,
        default=300,
        help="Print preprocessing progress every N frames.",
    )
    return parser.parse_args()


def read_video_metadata(cap):
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    if not math.isfinite(fps) or fps <= 0:
        fallback_fps = 30.0
        print(f"Warning: invalid FPS metadata ({fps}). Falling back to {fallback_fps}.")
        fps = fallback_fps

    duration = frame_count / fps if frame_count > 0 else None
    return fps, frame_count, width, height, duration


def inspect_video(path):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return None

    fps = float(cap.get(cv2.CAP_PROP_FPS))
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = frame_count / fps if fps > 0 else None
    cap.release()
    return {
        "fps": fps,
        "frame_count": frame_count,
        "duration": duration,
    }


def format_seconds(seconds):
    if seconds is None or not math.isfinite(seconds):
        return "unknown"
    return f"{seconds:.2f}s"


def normalize_preprocess_outputs(outputs):
    if not isinstance(outputs, (tuple, list)):
        raise TypeError("preprocess_frame must return a tuple/list of frames.")

    if len(outputs) < 4:
        raise ValueError(
            "preprocess_frame must return at least 4 frames: "
            "resized, masked, processed, cropped."
        )

    resized_frame, masked_frame, processed_frame, cropped_frame = outputs[:4]
    return resized_frame, masked_frame, processed_frame, cropped_frame


def build_preprocessing_output_paths():
    return {
        "resized": PROCESSED_DATA_DIR / "1_resized.mp4",
        "masked": PROCESSED_DATA_DIR / "2_white_masked.mp4",
        "processed": PROCESSED_DATA_DIR / "3_processed_blur.mp4",
        "cropped": PROCESSED_DATA_DIR / "4_roi_cropped.mp4",
    }


def print_output_summaries(output_paths):
    print("Verified preprocessing outputs:")
    for label, path in output_paths.items():
        summary = inspect_video(path)
        if summary is None:
            print(f"- {label}: could not reopen {path}")
            continue

        print(
            f"- {label}: "
            f"frames={summary['frame_count']}, "
            f"fps={summary['fps']:.3f}, "
            f"duration={format_seconds(summary['duration'])}"
        )


def export_preprocessing_stages(video_path, preview=False, progress_every=300):
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Can not open video at {video_path}")

    fps, total_frames, width, height, duration = read_video_metadata(cap)
    out_width, out_height = 1280, 720
    output_paths = build_preprocessing_output_paths()

    print("Stage 1/3 - Preprocessing export")
    print(f"Input video: {video_path}")
    print(f"Input size: {width} x {height}")
    print(f"Input FPS: {fps:.3f}")
    print(f"Input frames: {total_frames}")
    print(f"Input duration: {format_seconds(duration)}")

    writer_resized = None
    writer_masked = None
    writer_processed = None
    writer_cropped = None
    processed_frames = 0
    start_time = time.perf_counter()

    try:
        writer_resized = CustomVideoWriter(output_paths["resized"], fps, out_width, out_height, is_color=True)
        writer_masked = CustomVideoWriter(output_paths["masked"], fps, out_width, out_height, is_color=True)
        writer_processed = CustomVideoWriter(output_paths["processed"], fps, out_width, out_height, is_color=False)
        writer_cropped = CustomVideoWriter(output_paths["cropped"], fps, out_width, out_height, is_color=False)

        while True:
            ret, frame = cap.read()
            if not ret:
                print("Preprocessing export complete.")
                break

            resized_frame, masked_frame, processed_frame, cropped_frame = normalize_preprocess_outputs(
                preprocess_frame(frame)
            )

            writer_resized.write(resized_frame)
            writer_masked.write(masked_frame)
            writer_processed.write(processed_frame)
            writer_cropped.write(cropped_frame)
            processed_frames += 1

            if preview:
                cv2.imshow(f"1. Resized ({out_width}x{out_height})", resized_frame)
                cv2.imshow("2. White Masked", masked_frame)
                cv2.imshow("3. Grayscale + Blur", processed_frame)
                cv2.imshow("4. ROI Cropped", cropped_frame)

                if cv2.waitKey(1) & 0xFF == ord("q"):
                    print("User interrupted preprocessing preview.")
                    break

            if progress_every > 0 and processed_frames % progress_every == 0:
                elapsed = time.perf_counter() - start_time
                processing_fps = processed_frames / elapsed if elapsed > 0 else 0.0
                exported_duration = processed_frames / fps

                progress_message = (
                    f"[preprocessing {processed_frames}/{total_frames}] "
                    f"exported={format_seconds(exported_duration)} "
                    f"processing_speed={processing_fps:.2f} fps"
                )

                if total_frames > 0 and processing_fps > 0:
                    remaining_frames = max(total_frames - processed_frames, 0)
                    eta_seconds = remaining_frames / processing_fps
                    progress_message += f" eta={format_seconds(eta_seconds)}"

                print(progress_message)

    finally:
        cap.release()
        for writer in (
            writer_resized,
            writer_masked,
            writer_processed,
            writer_cropped,
        ):
            if writer is not None:
                writer.release()
        cv2.destroyAllWindows()

    elapsed = time.perf_counter() - start_time
    print(f"Preprocessing frames exported: {processed_frames}")
    print(f"Preprocessing wall-clock time: {format_seconds(elapsed)}")
    print_output_summaries(output_paths)
    return output_paths


def main():
    args = parse_args()
    video_path = Path(args.input)

    preprocessing_paths = export_preprocessing_stages(
        video_path=video_path,
        preview=args.preview_preprocessing,
        progress_every=args.progress_every,
    )

    print("\nStage 2/3 - Lane detection")
    lane_output_paths = build_lane_output_paths()
    lane_output_paths["root_dir"].mkdir(parents=True, exist_ok=True)
    run_fullflow(video_path=video_path, output_paths=lane_output_paths)

    print("\nStage 3/3 - Object detection and classic tracking")
    tracking_result = run_tracking(
        video_path=video_path,
        config_path=lane_output_paths["config"],
        preview=args.preview_tracking,
    )

    print("\nFull pipeline completed.")
    print(f"Preprocessing outputs: {PROCESSED_DATA_DIR}")
    print(f"Lane-detection outputs: {lane_output_paths['root_dir']}")
    print(f"Classic tracking outputs: {CLASSIC_TRACKING_DIR}")
    print(f"Final tracking video: {tracking_result['output_video']}")
    print(f"Final counting summary: {tracking_result['summary_path']}")


if __name__ == "__main__":
    main()
