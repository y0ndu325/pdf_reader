import streamlit as st
import fitz  # PyMuPDF
import cv2
import numpy as np
from PIL import Image
import io

def _nms(boxes: np.ndarray, iou_threshold: float = 0.3) -> list[int]:
    """Simple Non-Maximum Suppression by area overlap."""
    if len(boxes) == 0:
        return []
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas  = (x2 - x1) * (y2 - y1)
    order  = areas.argsort()[::-1]
    keep   = []
    while order.size > 0:
        i = order[0]
        keep.append(int(i))
        if order.size == 1:
            break
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.maximum(0, xx2 - xx1) * np.maximum(0, yy2 - yy1)
        iou   = inter / (areas[i] + areas[order[1:]] - inter + 1e-6)
        order = order[1:][iou < iou_threshold]
    return keep

st.set_page_config(
    page_title="PDF Symbol Finder",
    page_icon="🔍",
    layout="wide"
)

st.title("🔍 PDF Symbol Finder")
st.markdown("Загрузите PDF и изображение символа — приложение найдёт его на всех страницах.")

# ── Sidebar settings ──────────────────────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ Настройки")

    dpi = st.slider("DPI рендеринга страниц", 100, 300, 200, 50,
                    help="Чем выше DPI, тем точнее поиск, но медленнее обработка.")

    threshold = st.slider("Порог схожести (Threshold)", 0.50, 0.99, 0.80, 0.01,
                          help="0.99 = очень строгое совпадение, 0.50 = мягкое.")

    scales_input = st.multiselect(
        "Масштабы поиска",
        options=[0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.5],
        default=[0.8, 0.9, 1.0, 1.1, 1.2],
        help="Шаблон будет масштабироваться к каждому значению перед поиском."
    )
    scales = sorted(scales_input) if scales_input else [1.0]

match_method = cv2.TM_CCOEFF_NORMED
use_sqdiff = False

# ── File uploaders ─────────────────────────────────────────────────────────────
col1, col2 = st.columns(2)
with col1:
    pdf_file  = st.file_uploader("📄 Загрузите PDF", type=["pdf"])
with col2:
    tmpl_file = st.file_uploader("🖼️ Загрузите шаблон символа", type=["png", "jpg", "jpeg", "bmp", "tiff"])

if pdf_file and tmpl_file:
    st.divider()

    # ── Load template ──────────────────────────────────────────────────────────
    tmpl_pil  = Image.open(tmpl_file).convert("RGB")
    tmpl_gray = np.array(tmpl_pil.convert("L"))
    th, tw    = tmpl_gray.shape[:2]

    st.subheader("Шаблон символа")
    st.image(tmpl_pil, width=min(200, tw * 2), caption=f"Размер: {tw}×{th} px")

    # ── Start search button ────────────────────────────────────────────────────
    if st.button("🚀 Начать поиск", use_container_width=True, type="primary"):

        pdf_bytes = pdf_file.read()
        doc = fitz.open(stream=pdf_bytes, filetype="pdf")
        total_pages = len(doc)

        found_pages   = {}   # page_num (1-based) -> list of (x,y,w,h) boxes
        preview_images = {}  # page_num -> PIL Image with boxes drawn

        progress_bar = st.progress(0, text="Обработка страниц…")
        status_text  = st.empty()

        mat = fitz.Matrix(dpi / 72, dpi / 72)

        for page_idx in range(total_pages):
            progress = (page_idx + 1) / total_pages
            status_text.text(f"Страница {page_idx + 1} / {total_pages}")
            progress_bar.progress(progress, text=f"Обработка страниц… {page_idx+1}/{total_pages}")

            page = doc[page_idx]
            pix  = page.get_pixmap(matrix=mat, alpha=False)
            img_array = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.h, pix.w, 3)
            page_gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)

            page_h, page_w = page_gray.shape
            boxes_on_page  = []

            for scale in scales:
                new_w = max(1, int(tw * scale))
                new_h = max(1, int(th * scale))

                # Skip if template is larger than the page
                if new_w >= page_w or new_h >= page_h:
                    continue

                scaled_tmpl = cv2.resize(tmpl_gray, (new_w, new_h),
                                         interpolation=cv2.INTER_AREA)

                result = cv2.matchTemplate(page_gray, scaled_tmpl, match_method)

                if use_sqdiff:
                    # For SQDIFF lower is better → invert for consistent logic
                    _, max_val, _, _ = cv2.minMaxLoc(result)
                    locations = np.where(result <= (1 - threshold))
                else:
                    locations = np.where(result >= threshold)

                for pt in zip(*locations[::-1]):  # (x, y)
                    boxes_on_page.append((int(pt[0]), int(pt[1]), new_w, new_h))

            # ── NMS to collapse overlapping boxes ─────────────────────────────
            if boxes_on_page:
                boxes_np = np.array([[x, y, x + w, y + h]
                                     for x, y, w, h in boxes_on_page], dtype=np.float32)
                keep = _nms(boxes_np, iou_threshold=0.3)
                final_boxes = [boxes_on_page[i] for i in keep]

                page_num = page_idx + 1  # 1-based
                found_pages[page_num] = final_boxes

                # Build preview with boxes always drawn
                preview = img_array.copy()
                for (bx, by, bw, bh) in final_boxes:
                    cv2.rectangle(preview,
                                  (bx, by), (bx + bw, by + bh),
                                  (255, 50, 50), max(2, bw // 30))
                preview_images[page_num] = Image.fromarray(preview)

        doc.close()
        progress_bar.progress(1.0, text="Готово ✅")
        status_text.empty()

        # ── Results ────────────────────────────────────────────────────────────
        st.divider()
        if not found_pages:
            st.warning("🔎 Символ не найден ни на одной странице. "
                       "Попробуйте снизить порог схожести или добавить масштабы.")
        else:
            st.success(f"✅ Символ найден на **{len(found_pages)}** "
                       f"из {total_pages} страниц!")

            # ── Generate result.txt ────────────────────────────────────────────
            result_txt = "Найденные страницы:\n" + \
                         "\n".join(f"Страница {p}" for p in sorted(found_pages)) + \
                         f"\n\nВсего: {len(found_pages)} / {total_pages} страниц\n"

            # ── Download button ────────────────────────────────────────────────
            st.download_button("⬇️ Скачать result.txt",
                               data=result_txt.encode("utf-8"),
                               file_name="result.txt",
                               mime="text/plain",
                               use_container_width=True)

            # ── Page list ──────────────────────────────────────────────────────
            st.subheader("📋 Найденные страницы")
            st.code(", ".join(str(p) for p in sorted(found_pages)), language=None)

            # ── Previews ───────────────────────────────────────────────────────
            st.subheader("🖼️ Превью найденных страниц")
            cols_per_row = 2
            page_nums = sorted(found_pages.keys())
            for row_start in range(0, len(page_nums), cols_per_row):
                row_pages = page_nums[row_start:row_start + cols_per_row]
                cols = st.columns(cols_per_row)
                for col, pnum in zip(cols, row_pages):
                    with col:
                        n_found = len(found_pages[pnum])
                        st.image(preview_images[pnum],
                                 caption=f"Стр. {pnum} — найдено совпадений: {n_found}",
                                 use_container_width=True)
