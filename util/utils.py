import zipfile
import json
from pathlib import Path

import numpy as np

def unzip_files(zip_path, extract_to):
    if extract_to.exists():
        print(f"{extract_to} already exists. Skipping unzip.")
        return
    
    if not zip_path.exists():
        print(f"{zip_path} not found.")
        return
    
    print(f"Unzipping {zip_path}...")
    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        zip_ref.extractall(extract_to)
    
    print("DONE!")

def interpolate_x(line, y):
    # Tính tọa độ x của một đường thẳng tại mức y cho trước.
    x1, y1, x2, y2 = line
    if y2 == y1:
        return float(x1)
    return x1 + (y - y1) * (x2 - x1) / float(y2 - y1)


def scale_line(line, src_width, src_height, dst_width, dst_height):
    # Scale một boundary line từ kích thước gốc sang kích thước đích.
    scale_x = dst_width / float(src_width)
    scale_y = dst_height / float(src_height)
    x1, y1, x2, y2 = line
    return (
        int(round(x1 * scale_x)),
        int(round(y1 * scale_y)),
        int(round(x2 * scale_x)),
        int(round(y2 * scale_y)),
    )


def build_lane_polygon(left_line, right_line):
    # Tạo polygon của một lane từ hai boundary line kề nhau.
    top_y = max(left_line[1], right_line[1])
    bottom_y = min(left_line[3], right_line[3])
    if bottom_y - top_y < 40:
        return None

    return np.array(
        [[
            (int(interpolate_x(left_line, top_y)), top_y),
            (int(interpolate_x(right_line, top_y)), top_y),
            (int(interpolate_x(right_line, bottom_y)), bottom_y),
            (int(interpolate_x(left_line, bottom_y)), bottom_y),
        ]],
        dtype=np.int32,
    )


def save_lane_config(config_data, config_path):
    # Lưu lane config ra file JSON.
    config_path = Path(config_path)
    config_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text(json.dumps(config_data, indent=2, ensure_ascii=False), encoding="utf-8")


def load_lane_config(config_path):
    # Đọc lane config từ file JSON.
    return json.loads(Path(config_path).read_text(encoding="utf-8"))


def get_boundaries_from_config(config_data):
    # Chuyển dữ liệu config về danh sách boundary line.
    left_boundaries = [tuple(line) for line in config_data["left_boundaries"]]
    right_boundaries = [tuple(line) for line in config_data["right_boundaries"]]
    return left_boundaries, right_boundaries    