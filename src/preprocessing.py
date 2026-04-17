import cv2
import numpy as np

def preprocess_frame(frame):
    """
    Tiền xử lý frame cho lane detection:

    Returns:
        masked_video    : ảnh sau khi tách màu trắng
        processed_video : ảnh sau grayscale + blur (chưa crop)
        cropped_video   : ảnh sau ROI
    """

    # Resize
    resized = cv2.resize(frame, (1280, 720), interpolation=cv2.INTER_AREA)

    # Chuyển sang HLS
    hls = cv2.cvtColor(resized, cv2.COLOR_BGR2HLS)
    h, l, s = cv2.split(hls)

    # Cân bằng sáng
    l = cv2.equalizeHist(l)
    hls_balanced = cv2.merge((h, l, s))

    # Tách màu trắng
    lower_white = np.array([0, 180, 0], dtype=np.uint8)
    upper_white = np.array([255, 255, 255], dtype=np.uint8)
    white_mask = cv2.inRange(hls_balanced, lower_white, upper_white)

    masked_video = cv2.bitwise_and(resized, resized, mask=white_mask)

    # Grayscale
    grayscale = cv2.cvtColor(masked_video, cv2.COLOR_BGR2GRAY)

    # Blur
    processed_video = cv2.GaussianBlur(grayscale, (5, 5), 0)

    # ================= ROI =================
    height, width = processed_video.shape

    roi_vertices = np.array([[
        (0, height),
        (width, height),
        (800, 280),
        (480, 280)
    ]], dtype=np.int32)

    roi_mask = np.zeros_like(processed_video)
    cv2.fillPoly(roi_mask, roi_vertices, 255)

    cropped_video = cv2.bitwise_and(processed_video, roi_mask)

    return resized, masked_video, processed_video, cropped_video, grayscale