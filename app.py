import os
from pathlib import Path
from PIL import Image
import streamlit as st
from ultralytics import YOLO

# Konfigurasi halaman
st.set_page_config(
    page_title="Deteksi Penyakit Daun Tomat - YOLOv11",
    page_icon="🍅",
    layout="wide",
)

# Folder penyimpanan hasil prediksi
OUTPUT_DIR = "hasil_testing"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Header utama
st.title("Deteksi Penyakit Daun Tomat (YOLOv11)")
st.markdown(
    "**Nama:** Zakia Aziel Eka Pratama &nbsp;|&nbsp; **NIM:** 241011400645"
)

# Sidebar identitas & pengaturan
with st.sidebar:
  st.header("Identitas Penyusun")
  st.write("**Nama:** Zakia Aziel Eka Pratama")
  st.write("**NIM:** 241011400645")
  st.divider()
  st.header("Pengaturan Deteksi")
  conf_threshold = st.slider(
      "Confidence Threshold",
      min_value=0.05,
      max_value=1.0,
      value=0.25,
      step=0.05,
  )

# Lokasi file bobot hasil training YOLOv11
MODEL_PATH = "best.pt"
if not os.path.exists(MODEL_PATH):
  st.error(
      "File `best.pt` tidak ditemukan. Pastikan `best.pt` berada di folder yang"
      " sama dengan `app.py`."
  )
  st.stop()


@st.cache_resource
def load_model(weights_path: str) -> YOLO:
  return YOLO(weights_path)


model = load_model(MODEL_PATH)

# Upload gambar
uploaded_file = st.file_uploader(
    "Upload gambar daun tomat",
    type=["jpg", "jpeg", "png"],
)

if uploaded_file is not None:
  image = Image.open(uploaded_file).convert("RGB")

  col1, col2 = st.columns(2)
  with col1:
    st.subheader("Gambar Asli")
    st.image(image, use_container_width=True)

  if st.button("Deteksi Penyakit", type="primary"):
    with st.spinner("Sedang memproses gambar..."):
      results = model.predict(image, conf=conf_threshold)
      plotted_bgr = results[0].plot()
      plotted_rgb = plotted_bgr[..., ::-1]
      result_img = Image.fromarray(plotted_rgb)

      save_name = f"hasil_{Path(uploaded_file.name).stem}.jpg"
      save_path = os.path.join(OUTPUT_DIR, save_name)
      result_img.save(save_path)

    with col2:
      st.subheader("Hasil Deteksi")
      st.image(result_img, use_container_width=True)

    st.success(f"Gambar hasil deteksi disimpan ke `{save_path}`")

    # Ringkasan objek terdeteksi
    boxes = results[0].boxes
    if boxes is not None and len(boxes) > 0:
      st.subheader("Ringkasan Deteksi")
      for box in boxes:
        cls_id = int(box.cls[0].item())
        cls_name = model.names.get(cls_id, f"Class {cls_id}")
        conf_score = float(box.conf[0].item())
        st.write(f"- **{cls_name}** (Confidence: `{conf_score:.2f}`)")
    else:
      st.info(
          "Tidak ada objek terdeteksi pada threshold saat ini. Coba turunkan"
          " nilai *Confidence Threshold*."
      )
