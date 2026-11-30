import os
import gdown
import numpy as np
import streamlit as st
from PIL import Image
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image

# ID Google Drive dari file model_daun_padi.h5 milikmu
file_id = '1OWi_aCkAja_Et084jqz2l7CeSufEpg0c'
output = 'model_daun_padi.h5'

# Otomatis download model jika belum ada di server
if not os.path.exists(output):
  with st.spinner('Sedang mengunduh model AI, mohon tunggu sebentar...'):
    url = f'https://drive.google.com/uc?id={file_id}'
    gdown.download(url, output, quiet=False)

# 1. Judul dan Deskripsi Aplikasi
st.title('🌱 Aplikasi Deteksi Penyakit Daun Padi')
st.write(
    'Unggah foto daun padi untuk mengetahui kondisinya secara instan'
    ' menggunakan model CNN.'
)


# 2. Memuat Model yang sudah dilatih
@st.cache_resource
def load_trained_model():
  model = load_model(output)
  return model


with st.spinner('Memuat model AI...'):
   model = load_trained_model()

# 3. Widget Upload File Gambar
uploaded_file = st.file_uploader(
    'Pilih foto daun padi...', type=['jpg', 'jpeg', 'png']
)

if uploaded_file is not None:
  # Menampilkan gambar yang diunggah
  image_pil = Image.open(uploaded_file)
  st.image(image_pil, caption='Foto Daun Padi yang Diuji', use_column_width=True)

  st.write('Menganalisis gambar...')

  # 4. Pra-pemrosesan gambar
  img = image_pil.resize((150, 150))
  x = image.img_to_array(img)
  x = np.expand_dims(x, axis=0)
  x /= 255.0

  # 5. Melakukan Prediksi
  prediction = model.predict(x)
  classes = ['folder terbakar', 'folder coklat', 'folder sehat']
  predicted_class = classes[np.argmax(prediction)]

  # 6. Menampilkan Hasil
  st.markdown('---')
  st.subheader('Hasil Analisis:')
  if predicted_class == 'folder sehat':
    st.success(f'Kondisi Daun: **{predicted_class}**')
  else:
    st.warning(f'Kondisi Daun: **{predicted_class}**')
