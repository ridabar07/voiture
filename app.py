import streamlit as st
import tensorflow as tf
from tensorflow.keras.preprocessing import image
import numpy as np
from PIL import Image

st.title("توقيع نوع الطوموبيلات")
st.write("حمل تصويرة باش يعرفها المودل")

@st.cache_resource
def load_model():
    return tf.keras.models.load_model("model_light.keras")

model = load_model()

uploaded_file = st.file_uploader("ختار تصويرة...", type=["jpg", "png", "jpeg"])

if uploaded_file is not None:
    img = Image.open(uploaded_file)
    st.image(img, caption="التصويرة اللي رفعتي", use_container_width=True)

    img_resized = img.resize((128, 128))
    img_array = image.img_to_array(img_resized) / 255.0
    img_batch = np.expand_dims(img_array, axis=0)

    preds = model.predict(img_batch)
    predicted_class = int(np.argmax(preds[0]))
    confidence = float(np.max(preds[0])) * 100

    st.write(f"الصنف المتوقع: الصنف {predicted_class}")
    st.write(f"نسبة الثقة: {confidence:.2f}%")
