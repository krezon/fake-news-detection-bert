import streamlit as st
import tensorflow as tf
import tensorflow_hub as hub
import tensorflow_text as text  # ⚠️ GEREKLİ
import numpy as np

# -----------------------------------
# SAYFA AYARLARI
# -----------------------------------
st.set_page_config(
    page_title="Fake News Detection (BERT)",
    layout="centered"
)

st.title("📰 Fake News Detection")
st.write("BERT tabanlı haber doğruluk sınıflandırma sistemi")

# -----------------------------------
# MODEL LOAD (CACHE'Lİ)
# -----------------------------------
@st.cache_resource
def load_model():
    model = tf.keras.models.load_model(
        "models/bert_streamlit",
        custom_objects={"KerasLayer": hub.KerasLayer}
    )
    return model

model = load_model()

# -----------------------------------
# KULLANICI GİRİŞİ
# -----------------------------------
user_text = st.text_area(
    "📝 Haber metnini gir:",
    height=200,
    placeholder="Buraya haber metnini yapıştır..."
)

THRESHOLD = 0.5  # istersen 0.6 yapabilirsin

# -----------------------------------
# TAHMİN BUTONU
# -----------------------------------
if st.button("🔍 Tahmin Et"):
    if user_text.strip() == "":
        st.warning("Lütfen bir metin gir.")
    else:
        with st.spinner("Model analiz ediyor..."):
            prob = model.predict([user_text])[0][0]

        st.write(f"**Gerçek olma olasılığı:** `{prob:.4f}`")

        if prob >= THRESHOLD:
            st.success("✅ Bu haber **GERÇEK**")
        else:
            st.error("❌ Bu haber **SAHTE**")
