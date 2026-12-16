
import streamlit as st
from ultralytics import YOLO
from PIL import Image
import tempfile
import os

st.set_page_config(
    page_title="Deteksi Penyakit Daun Tomat",
    page_icon="🍅",
    layout="centered"
)

st.title("🍅 Deteksi Penyakit Daun Tomat")
st.write(
    "Aplikasi deteksi penyakit daun tomat menggunakan YOLOv8."
)

@st.cache_resource
def load_model():
    return YOLO("model/best.pt")

model = load_model()

uploaded_file = st.file_uploader(
    "Unggah gambar daun tomat",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")

    st.subheader("Gambar yang diunggah")
    st.image(image, use_container_width=True)

    if st.button("Deteksi Penyakit"):
        with tempfile.NamedTemporaryFile(
            suffix=".jpg",
            delete=False
        ) as temp:
            image.save(temp.name)
            temp_path = temp.name

        try:
            results = model.predict(
                source=temp_path,
                conf=0.25,
                imgsz=640
            )

            result_image = results[0].plot()

            st.subheader("Hasil Deteksi")
            st.image(
                result_image[:, :, ::-1],
                use_container_width=True
            )

            if len(results[0].boxes) > 0:
                for box in results[0].boxes:
                    class_id = int(box.cls[0])
                    confidence = float(box.conf[0]) * 100
                    class_name = model.names[class_id]

                    st.success(
                        f"{class_name} - {confidence:.2f}%"
                    )
            else:
                st.warning(
                    "Tidak ditemukan objek yang terdeteksi."
                )

            st.caption(
                "Hasil merupakan prediksi model, bukan diagnosis pertanian."
            )

        finally:
            os.remove(temp_path)
