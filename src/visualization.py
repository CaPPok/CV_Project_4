import cv2
import numpy as np

from util.utils import build_lane_polygon


def draw_lines(image, lines, color, thickness):
    # Vẽ danh sách line lên một ảnh sao chép từ ảnh gốc.
    output = image.copy()
    for x1, y1, x2, y2 in lines:
        cv2.line(output, (x1, y1), (x2, y2), color, thickness)
    return output


def draw_lane_boundaries_overlay(image, left_boundaries, right_boundaries):
    # Tô màu các lane và vẽ toàn bộ boundary line.
    overlay = image.copy()
    filled = np.zeros_like(image)
    lane_colors = [
        (255, 120, 80),
        (80, 255, 120),
        (80, 220, 255),
        (255, 120, 255),
    ]
    lane_pairs = [
        (left_boundaries[0], left_boundaries[1], lane_colors[0]),
        (left_boundaries[1], left_boundaries[2], lane_colors[1]),
        (right_boundaries[0], right_boundaries[1], lane_colors[2]),
        (right_boundaries[1], right_boundaries[2], lane_colors[3]),
    ]

    for left_line, right_line, color in lane_pairs:
        polygon = build_lane_polygon(left_line, right_line)
        if polygon is not None:
            cv2.fillPoly(filled, polygon, color)

    overlay = cv2.addWeighted(overlay, 1.0, filled, 0.30, 0.0)
    return draw_lines(overlay, left_boundaries + right_boundaries, (0, 0, 255), 3)


def draw_hough_segments_overlay(image, segments):
    # Vẽ các Hough segment đã lọc lên frame resized để debug.
    overlay = image.copy()
    for x1, y1, x2, y2 in segments:
        cv2.line(overlay, (x1, y1), (x2, y2), (0, 255, 255), 2)

    cv2.putText(
        overlay,
        f"Hough segments: {len(segments)}",
        (20, 80),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (0, 255, 255),
        2,
        cv2.LINE_AA,
    )
    return overlay


def annotate_lane_detection_overlay(image, boundary_count):
    # Ghi thông tin số boundary line tìm được lên frame lane detection.
    cv2.putText(
        image,
        f"Detected boundary lines: {boundary_count}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.0,
        (0, 255, 0),
        2,
        cv2.LINE_AA,
    )
    return image


def annotate_fixed_lane_overlay(image):
    # Ghi nhãn cho frame lane cố định.
    cv2.putText(
        image,
        "Fixed lane config",
        (20, 80),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (0, 255, 0),
        2,
        cv2.LINE_AA,
    )
    return image


def annotate_rank_preview(image, rank, frame_index):
    # Ghi nhãn thứ hạng candidate preview.
    cv2.putText(
        image,
        f"Rank {rank} | Frame {frame_index}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.0,
        (0, 255, 0),
        2,
        cv2.LINE_AA,
    )
    return image


def annotate_best_frame(image, frame_index):
    # Ghi nhãn frame tốt nhất được chọn làm lane config.
    cv2.putText(
        image,
        f"Best frame: {frame_index}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.0,
        (0, 255, 0),
        2,
        cv2.LINE_AA,
    )
    return image


def draw_lane_polygons_overlay(frame, lane_polygons, lane_colors):
    # Tô màu các lane polygon đã dựng từ lane config.
    overlay = frame.copy()

    for polygon, color in zip(lane_polygons, lane_colors):
        cv2.fillPoly(overlay, polygon, color)

    lane_view = cv2.addWeighted(frame, 1.0, overlay, 0.22, 0.0)
    for polygon in lane_polygons:
        cv2.polylines(lane_view, polygon, isClosed=True, color=(0, 0, 255), thickness=2)

    return lane_view


def draw_tracks(frame, tracks, track_color, track_label_color):
    # Vẽ bounding box, ID và trace của từng track đã xác nhận.
    for track in tracks:
        x, y, box_w, box_h = track.bbox
        label = f"ID {track.track_id}"

        if track.lane_id is not None:
            label += f" L{track.lane_id + 1}"
        if not track.confirmed:
            label += " ?"

        cv2.rectangle(frame, (x, y), (x + box_w, y + box_h), track_color, 2)
        cv2.putText(
            frame,
            label,
            (x, max(20, y - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            track_label_color,
            2,
            cv2.LINE_AA,
        )

        if len(track.trace) >= 2:
            trace_points = np.array(track.trace[-20:], dtype=np.int32).reshape((-1, 1, 2))
            cv2.polylines(frame, [trace_points], False, track_color, 2)

    return frame


def annotate_tracking_overlay(
    frame,
    detections_count,
    confirmed_tracks_count,
    active_tracks_count,
    vehicle_count,
    lane_names,
    lane_counts,
    crossline=None,
    counting_line_color=(0, 0, 255),
):
    # Ghi các thông tin theo dõi và đếm xe lên frame tracking.
    cv2.putText(
        frame,
        f"Detections in lane ROI: {detections_count}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.0,
        (0, 255, 0),
        2,
        cv2.LINE_AA,
    )

    if crossline is not None:
        cv2.line(frame, crossline[0], crossline[1], counting_line_color, 3)

    cv2.putText(
        frame,
        f"Confirmed tracks: {confirmed_tracks_count}  Active tracks: {active_tracks_count}",
        (20, 80),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        f"Vehicle count: {vehicle_count}",
        (20, 120),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        counting_line_color,
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        "  ".join(f"{lane_name}: {lane_counts[index]}" for index, lane_name in enumerate(lane_names)),
        (20, 160),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        counting_line_color,
        2,
        cv2.LINE_AA,
    )
    return frame
