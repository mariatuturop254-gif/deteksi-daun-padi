import json
import numpy as np
from PIL import Image
import streamlit as st
import tensorflow as tf

st.set_page_config(
    page_title="Deteksi Penyakit Daun Padi (4 Kelas)",
    page_icon="🌾",
    layout="centered"
)

IMG_SIZE = (224, 224)

REKOMENDASI = {
    "blast": {
        "nama": "Blast (Blas)",
        "gejala": "Bercak berbentuk belah ketupat atau mata panah dengan pusat abu-abu/keputihan dan tepi kecokelatan pada daun.",
        "penanganan": "Atur pemupukan nitrogen agar tidak berlebihan, gunakan varietas tahan blas, dan aplikasikan fungisida berbahan aktif yang dianjurkan jika serangan meluas."
    },
    "blight": {
        "nama": "Bacterial Leaf Blight / Blight (Hawar Daun Bakteri)",
        "gejala": "Daun menguning hingga mengering mulai dari ujung atau tepi daun dan meluas ke arah pangkal.",
        "penanganan": "Jaga sistem pengairan (berselang/macak-macak), hindari pemupukan N berlebih, bersihkan gulma/sisa tanaman sakit, dan gunakan benih atau varietas yang tahan."
    },
    "normal": {
        "nama": "Normal (Sehat)",
        "gejala": "Warna daun hijau segar merata tanpa bercak penyakit atau layu abnormal.",
        "penanganan": "Pertahankan perawatan rutin: pemupukan berimbang, pengelolaan air yang tepat, serta pemantauan berkala di lahan."
    },
    "tungro": {
        "nama": "Tungro",
        "gejala": "Daun berubah warna menjadi kuning hingga jingga mulai dari ujung, anakan berkurang, dan tanaman tampak kerdil.",
        "penanganan": "Kendalikan serangga vektor wereng hijau, cabut dan musnahkan tanaman terinfeksi berat (rogueing), serta atur jadwal tanam serempak."
    }
}
class TrueDivideLayer(tf.keras.layers.Layer):
    def __init__(self, *args, **kwargs):
        kwargs.pop("dtype", None)
        super().__init__(**kwargs)
        self.extra_args = args

    def call(self, inputs, *args, **kwargs):
        if isinstance(inputs, (list, tuple)) and len(inputs) == 2:
            return tf.math.divide(inputs[0], inputs[1])
        divisor = args[0] if len(args) > 0 else (self.extra_args[0] if len(self.extra_args) > 0 else 127.5)
        return tf.math.divide(inputs, divisor)

    def get_config(self):
        config = super().get_config()
        return config


def muat_model_aman(model_path):
    custom_objs = {
        "TrueDivide": TrueDivideLayer,
        "true_divide": TrueDivideLayer,
    }
    try:
        return tf.keras.models.load_model(
            model_path, compile=False, custom_objects=custom_objs, safe_mode=False
        )
    except TypeError:
        return tf.keras.models.load_model(
            model_path, compile=False, custom_objects=custom_objs
        )
 
     
@st.cache_resource
def load_model_and_labels():
    with open("labels.json", "r", encoding="utf-8") as f:
        labels = json.load(f)

    num_classes = len(labels)

    # Sesuaikan susunan layer CNN ini dengan arsitektur di Colab
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(224, 224, 3)),
        tf.keras.layers.Conv2D(32, (3, 3), activation="relu"),
        tf.keras.layers.MaxPooling2D((2, 2)),
        tf.keras.layers.Conv2D(64, (3, 3), activation="relu"),
        tf.keras.layers.MaxPooling2D((2, 2)),
        tf.keras.layers.Conv2D(128, (3, 3), activation="relu"),
        tf.keras.layers.MaxPooling2D((2, 2)),
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(128, activation="relu"),
        tf.keras.layers.Dense(num_classes, activation="softmax"),
    ])

    model.load_weights("bobot_cnn.weights.h5", skip_mismatch=True)
    return model, labels

def preprocess_image(image: Image.Image) -> np.ndarray:
    img = image.convert("RGB").resize(IMG_SIZE)
    arr = np.asarray(img, dtype=np.float32) / 255.0
    return np.expand_dims(arr, axis=0)

st.title("🌾 Deteksi Penyakit Daun Padi")
st.write("Unggah foto daun padi atau ambil gambar lewat kamera untuk mendeteksi **Blast**, **Blight**, **Normal**, atau **Tungro**.")

try:
    model, labels = load_model_and_labels()
except Exception as e:
    st.error(f"Gagal memuat model atau labels.json. Pastikan kedua file ada di folder yang sama dengan app.py. Detail: {e}")
    st.stop()

sumber = st.radio("Pilih sumber gambar:", ["Unggah File", "Kamera"], horizontal=True)

gambar_input = None
if sumber == "Unggah File":
    uploaded = st.file_uploader("Pilih foto daun padi", type=["jpg", "jpeg", "png"])
    if uploaded is not None:
        gambar_input = Image.open(uploaded)
else:
    camera_photo = st.camera_input("Ambil foto daun padi")
    if camera_photo is not None:
        gambar_input = Image.open(camera_photo)

if gambar_input is not None:
    st.image(gambar_input, caption="Gambar Daun Padi", use_container_width=True)

    if st.button("Deteksi Sekarang", type="primary"):
        with st.spinner("Menganalisis gambar daun padi..."):
            processed = preprocess_image(gambar_input)
            preds = model.predict(processed, verbose=0)[0]
            top_idx = int(np.argmax(preds))
            pred_label = labels[top_idx]
            confidence = float(preds[top_idx]) * 100

        info = REKOMENDASI.get(pred_label.lower(), {
            "nama": pred_label,
            "gejala": "Informasi gejala belum tersedia.",
            "penanganan": "Lakukan pemeriksaan lanjutan pada tanaman padi."
        })

        st.subheader(f"Hasil Deteksi: {info['nama']}")
        st.metric("Tingkat Keyakinan", f"{confidence:.2f}%")
        st.write(f"**Gejala:** {info['gejala']}")
        st.write(f"**Saran Penanganan:** {info['penanganan']}")

        st.write("**Probabilitas Semua Kelas:**")
        prob_dict = {labels[i]: round(float(preds[i]) * 100, 2) for i in range(len(labels))}
        st.bar_chart(prob_dict)