import os
import json
from pathlib import Path
from typing import List, Dict

import cv2
import numpy as np
from PIL import Image

import streamlit as st
from ultralytics import YOLO

BASE_DIR = Path("artifacts")

MODEL_PATH = BASE_DIR / "yolo11s_mask_best.pt"
LABEL_MAP_PATH = BASE_DIR / "label_map.json"

CLASS_COLORS = {
    "with_mask": (0, 255, 0),      # xanh lá
    "without_mask": (0, 0, 255)    # đỏ
}


@st.cache_resource
def load_model():
    """Load YOLO model 1 lần và cache để inference nhanh."""
    model = YOLO(str(MODEL_PATH))
    return model


@st.cache_data
def load_label_map() -> Dict[int, str]:
    """Load file label_map.json -> {class_id: class_name}."""
    with open(LABEL_MAP_PATH, "r") as f:
        label_map = json.load(f)
    return {int(k): v for k, v in label_map.items()}


def draw_predictions(
    image: np.ndarray,
    results,
    label_map: Dict[int, str],
    conf_thres: float
):
    """
    Vẽ bbox + nhãn lên ảnh và đồng thời thống kê số lượng từng class.

    image: numpy BGR
    results: kết quả YOLO (results[0])
    """
    img_draw = image.copy()
    counts = {name: 0 for name in label_map.values()}

    if results.boxes is None or len(results.boxes) == 0:
        return img_draw, counts

    boxes = results.boxes.xyxy.cpu().numpy().astype(int)   # (N,4)
    confs = results.boxes.conf.cpu().numpy()              # (N,)
    clss = results.boxes.cls.cpu().numpy().astype(int)     # (N,)

    for box, conf, cls_id in zip(boxes, confs, clss):
        if conf < conf_thres:
            continue

        x1, y1, x2, y2 = box
        class_name = label_map.get(cls_id, str(cls_id))
        color = CLASS_COLORS.get(class_name, (255, 255, 0))

        # vẽ bbox
        cv2.rectangle(img_draw, (x1, y1), (x2, y2), color, 2)

        # text label
        label = f"{class_name} {conf:.2f}"
        (tw, th), baseline = cv2.getTextSize(
            label,
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            1
        )
        cv2.rectangle(
            img_draw,
            (x1, y1 - th - baseline),
            (x1 + tw, y1),
            color,
            -1
        )
        cv2.putText(
            img_draw,
            label,
            (x1, y1 - baseline),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 0, 0),
            1,
            cv2.LINE_AA
        )

        # cập nhật thống kê
        if class_name in counts:
            counts[class_name] += 1

    return img_draw, counts


def infer_on_image(
    pil_img: Image.Image,
    model,
    label_map: Dict[int, str],
    conf_thres: float,
    iou_thres: float,
):
    """
    Chạy model YOLO trên 1 ảnh PIL.
    Trả về:
        - ảnh đã vẽ bbox (PIL)
        - dict counts
    """
    # PIL -> numpy BGR
    img_rgb = np.array(pil_img)
    img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)

    # YOLO inference
    results = model.predict(
        source=img_bgr,
        conf=conf_thres,
        iou=iou_thres,
        verbose=False
    )[0]

    img_draw, counts = draw_predictions(
        img_bgr,
        results,
        label_map,
        conf_thres=conf_thres
    )

    # BGR -> RGB -> PIL
    img_draw_rgb = cv2.cvtColor(img_draw, cv2.COLOR_BGR2RGB)
    img_draw_pil = Image.fromarray(img_draw_rgb)

    return img_draw_pil, counts


def show_summary(counts_list: List[Dict[str, int]]):
    """Hiển thị tổng hợp số lượng mask / no-mask trên tất cả ảnh."""
    if not counts_list:
        return

    total = {}
    for c in counts_list:
        for k, v in c.items():
            total[k] = total.get(k, 0) + v

    total_people = sum(total.values())
    st.subheader("Tổng hợp trên tất cả ảnh:")
    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Số người đeo khẩu trang đúng", total.get("with_mask", 0))
    with col2:
        st.metric("Số người không đeo khẩu trang", total.get("without_mask", 0))
    with col3:
        st.metric("Tổng số người phát hiện", total_people)

    if total_people > 0:
        p_with = total.get("with_mask", 0) / total_people * 100
        p_without = total.get("without_mask", 0) / total_people * 100
        st.write(
            f"- Tỉ lệ **đeo khẩu trang đúng**: `{p_with:.1f}%`\n"
            f"- Tỉ lệ **không đeo khẩu trang**: `{p_without:.1f}%`"
        )


def main():
    st.set_page_config(
        page_title="Mask Detection Prototype",
        page_icon="😷",
        layout="wide"
    )

    st.title("😷 Ứng dụng phát hiện đeo khẩu trang (YOLO11s)")
    st.write(
        "Ứng dụng prototype sử dụng mô hình **YOLO11s** đã huấn luyện "
        "trên dataset khẩu trang. Bạn có thể upload một hoặc nhiều ảnh để kiểm tra."
    )

    # Sidebar config
    st.sidebar.header("⚙️ Thiết lập")
    conf_thres = st.sidebar.slider(
        "Confidence threshold",
        min_value=0.1,
        max_value=0.9,
        value=0.5,
        step=0.05
    )
    iou_thres = st.sidebar.slider(
        "IoU threshold (NMS)",
        min_value=0.3,
        max_value=0.9,
        value=0.5,
        step=0.05
    )
    st.sidebar.caption(
        "Gợi ý: nếu model bỏ sót nhiều người, thử giảm threshold; "
        "nếu bị nhiều bbox trùng lặp, thử tăng IoU / conf."
    )

    uploaded_files = st.file_uploader(
        "Chọn 1 hoặc nhiều ảnh",
        type=["jpg", "jpeg", "png"],
        accept_multiple_files=True
    )

    if not uploaded_files:
        st.info("👆 Hãy upload ít nhất 1 ảnh để bắt đầu.")
        return

    # Load model & label map
    model = load_model()
    label_map = load_label_map()

    all_counts = []

    for idx, file in enumerate(uploaded_files):
        st.markdown("---")
        st.subheader(f"Ảnh #{idx+1}: `{file.name}`")

        col_left, col_right = st.columns(2)

        with col_left:
            st.caption("Ảnh gốc")
            pil_img = Image.open(file).convert("RGB")
            st.image(pil_img, use_column_width=True)

        with col_right:
            st.caption("Kết quả dự đoán")
            out_img, counts = infer_on_image(
                pil_img,
                model,
                label_map,
                conf_thres=conf_thres,
                iou_thres=iou_thres
            )
            st.image(out_img, use_column_width=True)

            # hiển thị thống kê cho từng ảnh
            st.write("**Thống kê trên ảnh này:**")
            with_mask = counts.get("with_mask", 0)
            without_mask = counts.get("without_mask", 0)
            total = with_mask + without_mask

            col_a, col_b, col_c = st.columns(3)
            col_a.metric("Đeo khẩu trang đúng", with_mask)
            col_b.metric("Không đeo khẩu trang", without_mask)
            col_c.metric("Tổng số người", total)

        all_counts.append(counts)

    # tổng kết sau cùng
    st.markdown("---")
    show_summary(all_counts)

    st.caption(
        "Prototype này sử dụng mô hình YOLO11s được huấn luyện trên dataset khẩu trang của lab. "
        "Các artifact (trọng số, data.yaml, label_map.json) được lấy từ thư mục `mask_app_artifacts`."
    )


if __name__ == "__main__":
    main()
