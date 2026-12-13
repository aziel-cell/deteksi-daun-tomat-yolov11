import os
from PIL import Image
import streamlit as st
from ultralytics import YOLO

# Konfigurasi halaman aplikasi
st.set_page_config(
    page_title="Deteksi Penyakit Daun Tomat - YOLOv11",
    page_icon="🍅",
    layout="wide",
)

st.title("Deteksi Penyakit Daun Tomat (YOLOv11)")
st.markdown(
    "**Nama:** Zakia Aziel Eka Pratama | **NIM:** 241011400645"
)

with st.sidebar:
  st.subheader("Identitas")
  st.write("Nama: **Zakia Aziel Eka Pratama**")
  st.write("NIM: **241011400645**")
  conf = st.slider("Confidence", 0.1, 1.0, 0.25, 0.05)

model = YOLO("best.pt")

# Kontrol confidence threshold
conf_threshold = st.slider(
    "Confidence Threshold",
    min_value=0.1,
    max_value=0.9,
    value=0.25,
    step=0.05,
)

# Upload gambar daun tomat
uploaded_file = st.file_uploader(
    "Pilih gambar daun tomat",
    type=["jpg", "jpeg", "png"],
)

if uploaded_file is not None:
  img = Image.open(uploaded_file).convert("RGB")
  st.image(img, caption="Gambar Input", use_container_width=True)

  if st.button("Deteksi Penyakit"):
    with st.spinner("Sedang mendeteksi..."):
      results = model.predict(source=img, conf=conf_threshold)
      result = results[0]

      # Gambar hasil bounding box & label
      annotated_rgb = result.plot()
      annotated_img = Image.fromarray(annotated_rgb)

    st.image(
        annotated_img,
        caption="Hasil Deteksi YOLOv11",
        use_container_width=True,
    )

      OUTPUT_DIR = "hasil_testing"
      os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Simpan otomatis ke folder hasil_testing/
    save_name = f"hasil_{uploaded_file.name}"
    save_path = os.path.join(OUTPUT_DIR, save_name)
    annotated_img.save(save_path)
    st.success(f"Gambar hasil testing tersimpan di: `{save_path}`")

    # Tampilkan ringkasan objek yang terdeteksi
    if len(result.boxes) > 0:
      st.subheader("Detail Deteksi")
      for box in result.boxes:
        cls_id = int(box.cls[0].item())
        conf_score = float(box.conf[0].item())
        label_name = model.names.get(cls_id, f"Class {cls_id}")
        st.write(f"- **{label_name}** (Confidence: `{conf_score:.2f}`)")
    else:
      st.info(
          "Tidak ada objek terdeteksi pada threshold saat ini. Coba turunkan"
          " nilai *Confidence Threshold*."
      )
