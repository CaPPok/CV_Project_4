import argparse
import sys
from pathlib import Path

import cv2
import numpy as np


CURRENT_DIR = Path(__file__).resolve().parent
SRC_DIR = CURRENT_DIR.parent
PROJECT_ROOT = SRC_DIR.parent

for required_path in [str(PROJECT_ROOT), str(SRC_DIR)]:
    if required_path in sys.path:
        sys.path.remove(required_path)

sys.path.insert(0, str(SRC_DIR))
sys.path.insert(1, str(PROJECT_ROOT))

from config import CLASSIC_TRACKING_DIR, DEFAULT_VIDEO_INPUT, OUTPUT_DATA_DIR, PROJECT_ROOT
from classic_cv.tracker import MultiObjectTracker
from util.utils import (
    build_lane_polygon,
    get_boundaries_from_config,
    load_lane_config as load_lane_config_file,
    scale_line,
)
from video_writer import CustomVideoWriter
from visualization import annotate_tracking_overlay, draw_lane_polygons_overlay, draw_tracks


LANE_OUTPUT_DIR = OUTPUT_DATA_DIR / "lane_detection"
TRACKING_OUTPUT_VIDEO = CLASSIC_TRACKING_DIR / "classic_tracking_result.mp4"
TRACKING_SUMMARY_PATH = CLASSIC_TRACKING_DIR / "counting_summary.txt"


LANE_COLORS = [
    (255, 0, 0),
    (0, 255, 0),
    (0, 255, 255),
    (255, 0, 255),
]
TRACK_COLOR = (0, 255, 0)
TRACK_LABEL_COLOR = (255, 0, 0)
TRACKER_MIN_HITS = 3
TRACKER_MAX_MISSED = 8
TRACKER_MAX_CENTER_DISTANCE = 110.0
COUNTING_LINE_COLOR = (0, 0, 255)
CROSSLINE_Y_RATIO = 0.8


def parse_args():
    # Chỉ giữ lệnh chạy đầy đủ với preview và lưu output tracking.
    parser = argparse.ArgumentParser(description="Object detection, tracking va counting.")
    parser.add_argument(
        "--video",
        default=None,
        help="Đường dẫn video đầu vào. Nếu bỏ trống sẽ ưu tiên video trong lane config.",
    )
    parser.add_argument(
        "--config",
        default=str(LANE_OUTPUT_DIR / "lane_config.json"),
        help="Đường dẫn file lane config JSON.",
    )
    return parser.parse_args()


def resolve_repo_path(path_value):
    # Chuẩn hóa đường dẫn tương đối theo thư mục gốc của repo.
    path = Path(path_value)
    if path.is_absolute():
        return path
    return PROJECT_ROOT / path


def load_lane_config(config_path):
    # Đọc lane config đã được tạo từ lane_detection.py.
    config_path = resolve_repo_path(config_path)
    return load_lane_config_file(config_path)


def resolve_video_path(cli_video_path, config_data):
    # Xác định video đầu vào: ưu tiên CLI, sau đó tới video lưu trong lane config.
    if cli_video_path:
        return resolve_repo_path(cli_video_path)

    config_video = config_data.get("video_path")
    if config_video:
        config_video_path = resolve_repo_path(config_video)
        if config_video_path.exists():
            return config_video_path

    return DEFAULT_VIDEO_INPUT


def build_lane_roi(frame_shape, config_data):
    # Tạo lane mask và lane polygons từ lane_config.json thay vì dùng tọa độ cố định.
    frame_height, frame_width = frame_shape[:2]
    src_width = int(config_data["image_size"]["width"])
    src_height = int(config_data["image_size"]["height"])

    left_config_boundaries, right_config_boundaries = get_boundaries_from_config(config_data)
    left_boundaries = [
        scale_line(tuple(line), src_width, src_height, frame_width, frame_height)
        for line in left_config_boundaries
    ]
    right_boundaries = [
        scale_line(tuple(line), src_width, src_height, frame_width, frame_height)
        for line in right_config_boundaries
    ]

    lane_pairs = [
        (left_boundaries[0], left_boundaries[1]),
        (left_boundaries[1], left_boundaries[2]),
        (right_boundaries[0], right_boundaries[1]),
        (right_boundaries[1], right_boundaries[2]),
    ]

    lane_polygons = []
    lane_mask = np.zeros((frame_height, frame_width), dtype=np.uint8)

    for left_line, right_line in lane_pairs:
        polygon = build_lane_polygon(left_line, right_line)
        if polygon is None:
            continue
        lane_polygons.append(polygon)
        cv2.fillPoly(lane_mask, polygon, 255)

    return lane_mask, lane_polygons


def point_in_lane(mask, x, y):
    # Kiểm tra một điểm có nằm trong vùng lane mask hay không.
    height, width = mask.shape
    x = int(np.clip(x, 0, width - 1))
    y = int(np.clip(y, 0, height - 1))
    return mask[y, x] > 0


def lane_index_from_point(lane_polygons, x, y):
    # Xác định object đang nằm ở lane nào dựa trên polygon.
    point = (float(x), float(y))
    for lane_index, polygon in enumerate(lane_polygons):
        contour = polygon.reshape((-1, 1, 2)).astype(np.float32)
        if cv2.pointPolygonTest(contour, point, False) >= 0:
            return lane_index
    return None


def build_crossline(lane_mask, y_ratio=CROSSLINE_Y_RATIO):
    # Tạo counting line từ lane mask hiện tại.
    height, width = lane_mask.shape
    y = int(round((height - 1) * y_ratio))
    y = int(np.clip(y, 0, height - 1))

    row = lane_mask[y]
    xs = np.flatnonzero(row > 0)
    if xs.size == 0:
        return None

    return (int(xs[0]), y), (int(xs[-1]), y)


def track_crossed_crossline(track, crossline):
    # Kiểm tra quỹ đạo của track có cắt qua counting line hay chưa.
    if crossline is None or len(track.trace) < 2:
        return False

    line_left = min(crossline[0][0], crossline[1][0])
    line_right = max(crossline[0][0], crossline[1][0])
    line_y = float(crossline[0][1])

    for index in range(1, len(track.trace)):
        prev_x, prev_y = track.trace[index - 1]
        curr_x, curr_y = track.trace[index]

        if max(prev_y, curr_y) < line_y or min(prev_y, curr_y) > line_y:
            continue

        if abs(curr_y - prev_y) < 1e-6:
            crossing_x = 0.5 * (prev_x + curr_x)
        else:
            t = (line_y - prev_y) / (curr_y - prev_y)
            if t < 0.0 or t > 1.0:
                continue
            crossing_x = prev_x + t * (curr_x - prev_x)

        if line_left <= crossing_x <= line_right:
            return True

    return False


def save_counting_summary(summary_path, lane_names, lane_counts, vehicle_count, processed_frames):
    # Lưu tóm tắt kết quả counting ra file text để tiện đối chiếu báo cáo.
    summary_path = Path(summary_path)
    summary_path.parent.mkdir(parents=True, exist_ok=True)

    lines = [
        "Counting results:",
        *(f"{lane_name}: {lane_counts[index]}" for index, lane_name in enumerate(lane_names)),
        f"Total vehicles: {vehicle_count}",
        f"Processed frames: {processed_frames}",
    ]
    summary_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_tracking(video_path=None, config_path=LANE_OUTPUT_DIR / "lane_config.json", preview=True):
    # Chạy object detection/tracking/counting với lane config có sẵn.
    config_path = resolve_repo_path(config_path)
    config_data = load_lane_config(config_path)
    video_path = resolve_video_path(video_path, config_data)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {video_path}")

    config_width = int(config_data["image_size"]["width"])
    config_height = int(config_data["image_size"]["height"])
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    delay = max(1, int(1000 / fps))
    subtractor = cv2.createBackgroundSubtractorMOG2(history=300, varThreshold=50)
    TRACKING_OUTPUT_VIDEO.parent.mkdir(parents=True, exist_ok=True)
    writer = CustomVideoWriter(TRACKING_OUTPUT_VIDEO, fps, config_width, config_height, is_color=True)

    ret, first_frame = cap.read()
    if not ret:
        writer.release()
        cap.release()
        raise RuntimeError(f"Cannot read first frame from video: {video_path}")

    first_frame = cv2.resize(first_frame, (config_width, config_height), interpolation=cv2.INTER_AREA)
    lane_mask, lane_polygons = build_lane_roi(first_frame.shape, config_data)
    crossline = build_crossline(lane_mask)

    tracker = MultiObjectTracker(
        min_hits=TRACKER_MIN_HITS,
        max_missed=TRACKER_MAX_MISSED,
        max_center_distance=TRACKER_MAX_CENTER_DISTANCE,
    )
    counted_track_ids = set()
    vehicle_count = 0
    lane_counts = [0] * len(lane_polygons)
    lane_names = [f"L{index + 1}" for index in range(len(lane_polygons))]

    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    processed_frames = 0
    kernel_close = np.ones((5, 5), np.uint8)

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.resize(frame, (config_width, config_height), interpolation=cv2.INTER_AREA)
            frame_with_lanes = draw_lane_polygons_overlay(frame, lane_polygons, LANE_COLORS)
            roi_frame = cv2.bitwise_and(frame, frame, mask=lane_mask)

            fg_mask = subtractor.apply(roi_frame)
            _, fg_mask = cv2.threshold(fg_mask, 254, 255, cv2.THRESH_BINARY)
            fg_mask = cv2.bitwise_and(fg_mask, lane_mask)
            fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, kernel_close)
            fg_mask = cv2.dilate(fg_mask, None, iterations=1)

            contours, _ = cv2.findContours(fg_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            detections = []

            for contour in contours:
                area = cv2.contourArea(contour)
                if area <= 500:
                    continue

                x, y, box_w, box_h = cv2.boundingRect(contour)
                center_x = x + box_w // 2
                center_y = y + box_h // 2

                if not point_in_lane(lane_mask, center_x, center_y):
                    continue

                lane_id = lane_index_from_point(lane_polygons, center_x, center_y)
                if lane_id is None:
                    continue

                cv2.circle(frame_with_lanes, (center_x, center_y), 3, TRACK_COLOR, -1)
                detections.append(
                    {
                        "bbox": [x, y, box_w, box_h],
                        "lane_id": lane_id,
                    }
                )

            tracks = tracker.update(detections)
            confirmed_tracks = [track for track in tracks if track.confirmed]
            draw_tracks(frame_with_lanes, confirmed_tracks, TRACK_COLOR, TRACK_LABEL_COLOR)

            for track in confirmed_tracks:
                if track.track_id in counted_track_ids:
                    continue
                if not track_crossed_crossline(track, crossline):
                    continue

                counted_track_ids.add(track.track_id)
                vehicle_count += 1
                if track.lane_id is not None and 0 <= track.lane_id < len(lane_counts):
                    lane_counts[track.lane_id] += 1

            frame_with_lanes = annotate_tracking_overlay(
                frame=frame_with_lanes,
                detections_count=len(detections),
                confirmed_tracks_count=len(confirmed_tracks),
                active_tracks_count=len(tracks),
                vehicle_count=vehicle_count,
                lane_names=lane_names,
                lane_counts=lane_counts,
                crossline=crossline,
                counting_line_color=COUNTING_LINE_COLOR,
            )

            writer.write(frame_with_lanes)
            processed_frames += 1

            if preview:
                cv2.imshow("Classic Tracking", frame_with_lanes)
                key = cv2.waitKey(delay) & 0xFF
                if key == ord("q"):
                    break
                if cv2.getWindowProperty("Classic Tracking", cv2.WND_PROP_VISIBLE) < 1:
                    break
    finally:
        writer.release()
        cap.release()
        cv2.destroyAllWindows()

    print("Counting results:")
    for index, lane_name in enumerate(lane_names):
        print(f"{lane_name}: {lane_counts[index]}")
    print(f"Total vehicles: {vehicle_count}")
    print(f"Processed frames: {processed_frames}")
    save_counting_summary(
        summary_path=TRACKING_SUMMARY_PATH,
        lane_names=lane_names,
        lane_counts=lane_counts,
        vehicle_count=vehicle_count,
        processed_frames=processed_frames,
    )
    print(f"Saved tracking video to: {TRACKING_OUTPUT_VIDEO}")
    print(f"Saved summary to: {TRACKING_SUMMARY_PATH}")
    return {
        "video_path": video_path,
        "config_path": config_path,
        "output_video": TRACKING_OUTPUT_VIDEO,
        "summary_path": TRACKING_SUMMARY_PATH,
        "processed_frames": processed_frames,
        "vehicle_count": vehicle_count,
        "lane_counts": lane_counts,
    }


def main():
    # Chạy object detection/tracking dựa trên lane config đã lưu từ lane_detection.py.
    args = parse_args()
    run_tracking(video_path=args.video, config_path=args.config, preview=True)


if __name__ == "__main__":
    main()
