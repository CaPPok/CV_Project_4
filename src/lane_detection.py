import argparse
import sys
from pathlib import Path

import cv2
import numpy as np


SRC_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SRC_DIR.parent

for required_path in [str(PROJECT_ROOT), str(SRC_DIR)]:
    if required_path in sys.path:
        sys.path.remove(required_path)

sys.path.insert(0, str(SRC_DIR))
sys.path.insert(1, str(PROJECT_ROOT))

from config.config import DEFAULT_VIDEO_INPUT, OUTPUT_DATA_DIR
from preprocessing import preprocess_frame
from util.utils import (
    get_boundaries_from_config,
    interpolate_x,
    load_lane_config,
    save_lane_config,
)
from video_writer import CustomVideoWriter
from visualization import (
    annotate_best_frame,
    annotate_fixed_lane_overlay,
    annotate_lane_detection_overlay,
    annotate_rank_preview,
    draw_hough_segments_overlay,
    draw_lane_boundaries_overlay,
)


LANE_OUTPUT_DIR = OUTPUT_DATA_DIR / "lane_detection"
DEFAULT_SAMPLE_COUNT = 10


def canny_edges(img, low_threshold=70, high_threshold=170):
    return cv2.Canny(img, low_threshold, high_threshold)


def line_length(line):
    x1, y1, x2, y2 = line
    return float(np.hypot(x2 - x1, y2 - y1))


def make_line(x_top, y_top, x_bottom, y_bottom):
    return (
        int(round(x_top)),
        int(round(y_top)),
        int(round(x_bottom)),
        int(round(y_bottom)),
    )


def weighted_kmeans_1d(values, weights, k, iterations=20):
    if len(values) == 0:
        return np.array([], dtype=np.int32)

    centroids = np.quantile(values, np.linspace(0.0, 1.0, k)).astype(np.float32)

    for _ in range(iterations):
        distances = np.abs(values[:, None] - centroids[None, :])
        labels = np.argmin(distances, axis=1)
        new_centroids = centroids.copy()

        for cluster_id in range(k):
            mask = labels == cluster_id
            if np.any(mask):
                new_centroids[cluster_id] = np.average(values[mask], weights=weights[mask])

        if np.allclose(new_centroids, centroids):
            break
        centroids = new_centroids

    distances = np.abs(values[:, None] - centroids[None, :])
    return np.argmin(distances, axis=1).astype(np.int32)


def detect_hough_segments(edges, image_shape):
    height, width = image_shape[:2]
    raw_lines = cv2.HoughLinesP(
        edges,
        1,
        np.pi / 180,
        18,
        np.array([]),
        minLineLength=25,
        maxLineGap=14,
    )

    filtered_segments = []
    if raw_lines is None:
        return filtered_segments

    min_length = max(70.0, height * 0.10)
    min_dy = max(45.0, height * 0.06)

    for line in raw_lines:
        x1, y1, x2, y2 = [int(v) for v in line.reshape(4)]
        if y1 > y2:
            x1, y1, x2, y2 = x2, y2, x1, y1

        segment = (x1, y1, x2, y2)
        dy = y2 - y1
        if dy < min_dy:
            continue

        length = line_length(segment)
        if length < min_length:
            continue

        slope = (x2 - x1) / float(dy)
        if not (0.05 <= abs(slope) <= 2.20):
            continue

        x_bottom = interpolate_x(segment, height - 1)
        if x_bottom < -0.15 * width or x_bottom > 1.15 * width:
            continue

        filtered_segments.append(segment)

    return filtered_segments


def fit_line_from_segments(segments, image_height):
    if len(segments) < 2:
        return None

    points = []
    weights = []

    for segment in segments:
        x1, y1, x2, y2 = segment
        length = line_length(segment)
        points.extend([(x1, y1), (x2, y2)])
        weights.extend([length, length])

    points = np.array(points, dtype=np.float32)
    y_coords = points[:, 1]
    x_coords = points[:, 0]
    weights = np.array(weights, dtype=np.float32)

    if np.ptp(y_coords) < 25:
        return None

    y_top = int(np.percentile(y_coords, 20))
    y_bottom = int(min(image_height - 1, np.percentile(y_coords, 95) + 10))
    if y_bottom - y_top < 60:
        return None

    a, b = np.polyfit(y_coords, x_coords, deg=1, w=weights)
    return make_line(a * y_top + b, y_top, a * y_bottom + b, y_bottom)


def cluster_boundaries(segments, image_shape, side):
    height = image_shape[0]
    y_ref = height - 1

    side_segments = []
    x_bottom_values = []
    slopes = []
    lengths = []

    for segment in segments:
        x1, y1, x2, y2 = segment
        dy = y2 - y1
        if dy == 0:
            continue

        slope = (x2 - x1) / float(dy)
        if side == "left" and slope >= 0:
            continue
        if side == "right" and slope <= 0:
            continue

        side_segments.append(segment)
        x_bottom_values.append(interpolate_x(segment, y_ref))
        slopes.append(slope)
        lengths.append(line_length(segment))

    if len(side_segments) < 3:
        return []

    x_bottom_values = np.array(x_bottom_values, dtype=np.float32)
    slopes = np.array(slopes, dtype=np.float32)
    lengths = np.array(lengths, dtype=np.float32)
    labels = weighted_kmeans_1d(x_bottom_values, lengths, k=3)

    boundaries = []
    for cluster_id in range(3):
        mask = labels == cluster_id
        if not np.any(mask):
            continue

        cluster_segments = [segment for segment, keep in zip(side_segments, mask) if keep]
        cluster_x = x_bottom_values[mask]
        cluster_slopes = slopes[mask]

        x_center = float(np.median(cluster_x))
        slope_center = float(np.median(cluster_slopes))
        x_tol = max(28.0, float(np.median(np.abs(cluster_x - x_center))) * 2.8)
        slope_tol = max(
            0.025,
            float(np.median(np.abs(cluster_slopes - slope_center))) * 2.8,
            abs(slope_center) * 0.45,
        )

        refined_segments = []
        for segment, x_bottom, slope in zip(cluster_segments, cluster_x, cluster_slopes):
            if abs(x_bottom - x_center) <= x_tol and abs(slope - slope_center) <= slope_tol:
                refined_segments.append(segment)

        if len(refined_segments) < 2:
            refined_segments = cluster_segments

        boundary = fit_line_from_segments(refined_segments, height)
        if boundary is not None:
            boundaries.append((interpolate_x(boundary, y_ref), boundary))

    boundaries.sort(key=lambda item: item[0])
    return [line for _, line in boundaries]


def adjust_boundaries(left_boundaries, right_boundaries, image_shape):
    if len(left_boundaries) != 3 or len(right_boundaries) != 3:
        return left_boundaries, right_boundaries

    height = image_shape[0]
    y_top = int(height * 0.47)
    y_bottom = height - 1

    left_boundaries = [
        make_line(interpolate_x(line, y_top), y_top, interpolate_x(line, y_bottom), y_bottom)
        for line in left_boundaries
    ]
    right_boundaries = [
        make_line(interpolate_x(line, y_top), y_top, interpolate_x(line, y_bottom), y_bottom)
        for line in right_boundaries
    ]

    left_center_top = interpolate_x(left_boundaries[2], y_top)
    left_center_bottom = interpolate_x(left_boundaries[2], y_bottom)
    right_center_top = interpolate_x(right_boundaries[0], y_top)
    right_center_bottom = interpolate_x(right_boundaries[0], y_bottom)

    gap_top = right_center_top - left_center_top
    gap_bottom = right_center_bottom - left_center_bottom

    left_lane_top = left_center_top - interpolate_x(left_boundaries[1], y_top)
    left_lane_bottom = left_center_bottom - interpolate_x(left_boundaries[1], y_bottom)
    right_lane_top = interpolate_x(right_boundaries[1], y_top) - right_center_top
    right_lane_bottom = interpolate_x(right_boundaries[1], y_bottom) - right_center_bottom

    target_gap_top = float(np.clip(0.16 * (left_lane_top + right_lane_top), 18.0, 52.0))
    target_gap_bottom = float(np.clip(0.16 * (left_lane_bottom + right_lane_bottom), 24.0, 82.0))

    if gap_top < target_gap_top or gap_bottom < target_gap_bottom:
        delta_top = max(0.0, target_gap_top - gap_top) * 0.5
        delta_bottom = max(0.0, target_gap_bottom - gap_bottom) * 0.5

        left_boundaries[2] = make_line(
            left_center_top - delta_top,
            y_top,
            left_center_bottom - delta_bottom,
            y_bottom,
        )
        right_boundaries[0] = make_line(
            right_center_top + delta_top,
            y_top,
            right_center_bottom + delta_bottom,
            y_bottom,
        )

    return left_boundaries, right_boundaries


def get_boundary_positions(boundaries, y):
    return [interpolate_x(line, y) for line in boundaries]


def has_valid_boundary_geometry(left_boundaries, right_boundaries, image_shape):
    if len(left_boundaries) != 3 or len(right_boundaries) != 3:
        return False

    height, width = image_shape[:2]
    y_top = int(height * 0.47)
    y_bottom = height - 1
    min_gap_top = max(12.0, width * 0.01)
    min_gap_bottom = max(28.0, width * 0.02)

    boundaries = left_boundaries + right_boundaries
    xs_top = get_boundary_positions(boundaries, y_top)
    xs_bottom = get_boundary_positions(boundaries, y_bottom)

    for index in range(len(boundaries) - 1):
        gap_top = xs_top[index + 1] - xs_top[index]
        gap_bottom = xs_bottom[index + 1] - xs_bottom[index]
        if gap_top <= min_gap_top or gap_bottom <= min_gap_bottom:
            return False

    for i in range(len(boundaries) - 1):
        for j in range(i + 1, len(boundaries)):
            diff_top = xs_top[j] - xs_top[i]
            diff_bottom = xs_bottom[j] - xs_bottom[i]
            if diff_top <= 0 or diff_bottom <= 0:
                return False
            if diff_top * diff_bottom <= 0:
                return False

    return True


def score_boundaries(left_boundaries, right_boundaries, image_shape):
    if not has_valid_boundary_geometry(left_boundaries, right_boundaries, image_shape):
        return -1.0

    height = image_shape[0]
    y_top = int(height * 0.47)
    y_bottom = height - 1

    left_outer = interpolate_x(left_boundaries[1], y_bottom) - interpolate_x(left_boundaries[0], y_bottom)
    left_inner = interpolate_x(left_boundaries[2], y_bottom) - interpolate_x(left_boundaries[1], y_bottom)
    right_inner = interpolate_x(right_boundaries[1], y_bottom) - interpolate_x(right_boundaries[0], y_bottom)
    right_outer = interpolate_x(right_boundaries[2], y_bottom) - interpolate_x(right_boundaries[1], y_bottom)
    center_gap = interpolate_x(right_boundaries[0], y_top) - interpolate_x(left_boundaries[2], y_top)

    widths = [left_outer, left_inner, right_inner, right_outer]
    if min(widths) <= 20:
        return -1.0

    symmetry_penalty = abs(left_outer - right_outer) + abs(left_inner - right_inner)
    width_bonus = sum(widths)
    center_bonus = max(center_gap, 0.0)
    return width_bonus + center_bonus - 0.5 * symmetry_penalty


def detect_lane_frame(frame):
    resized, _, _, cropped_img, _ = preprocess_frame(frame)
    edges = canny_edges(cropped_img)
    segments = detect_hough_segments(edges, resized.shape)
    hough_overlay = draw_hough_segments_overlay(resized, segments)
    left_boundaries = cluster_boundaries(segments, resized.shape, side="left")
    right_boundaries = cluster_boundaries(segments, resized.shape, side="right")
    geometry_valid = False

    if len(left_boundaries) == 3 and len(right_boundaries) == 3:
        left_boundaries, right_boundaries = adjust_boundaries(left_boundaries, right_boundaries, resized.shape)
        overlay = draw_lane_boundaries_overlay(resized, left_boundaries, right_boundaries)
        geometry_valid = has_valid_boundary_geometry(left_boundaries, right_boundaries, resized.shape)
        score = score_boundaries(left_boundaries, right_boundaries, resized.shape)
    else:
        overlay = resized.copy()
        score = -1.0

    overlay = annotate_lane_detection_overlay(overlay, len(left_boundaries) + len(right_boundaries))

    return {
        "frame": resized,
        "edges": edges,
        "hough_overlay": hough_overlay,
        "overlay": overlay,
        "left_boundaries": left_boundaries,
        "right_boundaries": right_boundaries,
        "score": score,
        "geometry_valid": geometry_valid,
    }


def build_lane_output_paths():
    output_dir = Path(LANE_OUTPUT_DIR)
    return {
        "root_dir": output_dir,
        "config": output_dir / "lane_config.json",
        "edges_video": output_dir / "1_lane_edges.mp4",
        "hough_video": output_dir / "2_hough_segments.mp4",
        "overlay_video": output_dir / "3_lane_detect_overlay.mp4",
        "fixed_output_video": output_dir / "4_lane_detect_fixed.mp4",
        "best_preview": output_dir / "best_lane_config.png",
        "top_frames_dir": output_dir / "top_lane",
    }


def create_debug_writers(output_paths, fps, image_shape):
    height, width = image_shape[:2]
    return {
        "edges": CustomVideoWriter(output_paths["edges_video"], fps, width, height, is_color=False),
        "hough": CustomVideoWriter(output_paths["hough_video"], fps, width, height, is_color=True),
        "overlay": CustomVideoWriter(output_paths["overlay_video"], fps, width, height, is_color=True),
    }


def release_writers(writers):
    for writer in writers.values():
        writer.release()


def build_lane_config(video_path, frame_index, left_boundaries, right_boundaries, image_shape):
    return {
        "video_path": str(video_path),
        "frame_index": int(frame_index),
        "image_size": {
            "width": int(image_shape[1]),
            "height": int(image_shape[0]),
        },
        "left_boundaries": [list(line) for line in left_boundaries],
        "right_boundaries": [list(line) for line in right_boundaries],
    }


def render_fixed_overlay(frame, config_data):
    width = int(config_data["image_size"]["width"])
    height = int(config_data["image_size"]["height"])
    resized = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
    left_boundaries, right_boundaries = get_boundaries_from_config(config_data)
    overlay = draw_lane_boundaries_overlay(resized, left_boundaries, right_boundaries)
    return annotate_fixed_lane_overlay(overlay)


def read_frame_at(video_path, frame_index):
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Khong mo duoc video: {video_path}")

    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_index))
        ret, frame = cap.read()
        if not ret:
            return None
        return frame
    finally:
        cap.release()


def select_top_frames(video_path, top_k=10, output_paths=None):
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Khong mo duoc video: {video_path}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    candidates = []
    frame_index = 0
    writers = {}

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            result = detect_lane_frame(frame)
            if output_paths is not None:
                if not writers:
                    writers = create_debug_writers(output_paths, fps, result["frame"].shape)
                writers["edges"].write(result["edges"])
                writers["hough"].write(result["hough_overlay"])
                writers["overlay"].write(result["overlay"])

            if result["geometry_valid"] and result["score"] >= 0:
                candidates.append(
                    {
                        "frame_index": frame_index,
                        "score": result["score"],
                        "left_boundaries": result["left_boundaries"],
                        "right_boundaries": result["right_boundaries"],
                        "image_shape": result["frame"].shape,
                    }
                )

            frame_index += 1
            if frame_index % 50 == 0 or frame_index == total_frames:
                print(f"Scanned {frame_index}/{total_frames} frames...")
    finally:
        cap.release()
        if writers:
            release_writers(writers)

    candidates.sort(key=lambda item: item["score"], reverse=True)
    return candidates[:top_k]


def save_candidate_previews(video_path, candidates, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    for rank, candidate in enumerate(candidates, start=1):
        frame = read_frame_at(video_path, candidate["frame_index"])
        if frame is None:
            continue

        resized, _, _, _, _ = preprocess_frame(frame)
        overlay = draw_lane_boundaries_overlay(
            resized,
            candidate["left_boundaries"],
            candidate["right_boundaries"],
        )
        overlay = annotate_rank_preview(overlay, rank, candidate["frame_index"])
        file_path = output_dir / f"top_{rank:02d}_frame_{candidate['frame_index']:04d}.png"
        cv2.imwrite(str(file_path), overlay)


def run_fullflow(video_path, output_paths):
    candidates = select_top_frames(video_path, top_k=DEFAULT_SAMPLE_COUNT, output_paths=output_paths)
    if not candidates:
        raise RuntimeError("Khong tim thay frame nao co du 6 boundary de tao config.")

    save_candidate_previews(video_path, candidates, output_paths["top_frames_dir"])
    best = candidates[0]

    config_data = build_lane_config(
        video_path=video_path,
        frame_index=best["frame_index"],
        left_boundaries=best["left_boundaries"],
        right_boundaries=best["right_boundaries"],
        image_shape=best["image_shape"],
    )
    save_lane_config(config_data, output_paths["config"])

    best_frame = read_frame_at(video_path, best["frame_index"])
    if best_frame is not None:
        best_resized, _, _, _, _ = preprocess_frame(best_frame)
        best_overlay = draw_lane_boundaries_overlay(best_resized, best["left_boundaries"], best["right_boundaries"])
        best_overlay = annotate_best_frame(best_overlay, best["frame_index"])
        cv2.imwrite(str(output_paths["best_preview"]), best_overlay)

    print(f"Saved lane edges video to: {output_paths['edges_video']}")
    print(f"Saved Hough-segment video to: {output_paths['hough_video']}")
    print(f"Saved lane overlay video to: {output_paths['overlay_video']}")
    print(f"Saved top {len(candidates)} candidate previews to: {output_paths['top_frames_dir']}")
    print(f"Saved lane config to: {output_paths['config']}")
    print(f"Best frame index: {best['frame_index']}")

    apply_existing_config(video_path, output_paths["config"], output_paths["fixed_output_video"])


def apply_existing_config(video_path, config_path, output_video_path):
    config_data = load_lane_config(config_path)
    output_video_path.parent.mkdir(parents=True, exist_ok=True)

    width = int(config_data["image_size"]["width"])
    height = int(config_data["image_size"]["height"])

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Khong mo duoc video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    writer = CustomVideoWriter(output_video_path, fps, width, height, is_color=True)

    processed_frames = 0
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            overlay = render_fixed_overlay(frame, config_data)
            writer.write(overlay)
            processed_frames += 1
    finally:
        cap.release()
        writer.release()

    print(f"Saved fixed-lane video to: {output_video_path}")
    print(f"Processed frames: {processed_frames}")


def parse_args():
    parser = argparse.ArgumentParser(description="Lane detection.")
    parser.add_argument(
        "--mode",
        choices=["fullflow", "use-config"],
        default="fullflow",
        help="Che do chay.",
    )
    parser.add_argument(
        "--video",
        default=str(DEFAULT_VIDEO_INPUT),
        help="Duong dan video dau vao.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    video_path = Path(args.video)
    output_paths = build_lane_output_paths()
    output_paths["root_dir"].mkdir(parents=True, exist_ok=True)

    if args.mode == "fullflow":
        run_fullflow(video_path=video_path, output_paths=output_paths)
        return

    apply_existing_config(
        video_path=video_path,
        config_path=output_paths["config"],
        output_video_path=output_paths["fixed_output_video"],
    )


if __name__ == "__main__":
    main()
