import streamlit as st
import os
import pandas as pd
from PIL import Image
import numpy as np
from tensorflow.keras.applications.mobilenet_v2 import MobileNetV2, preprocess_input
from tensorflow.keras.preprocessing import image as keras_image
from sklearn.metrics.pairwise import cosine_similarity
import urllib.request
import tempfile


st.set_page_config(page_title="Visual Product Matcher", layout="wide")


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PRODUCT_FOLDER = os.path.join(BASE_DIR, "sample_dataset", "images")
METADATA_FILE = os.path.join(BASE_DIR, "sample_dataset", "metadata.csv")


if os.path.exists(METADATA_FILE):
    metadata = pd.read_csv(METADATA_FILE)
else:
    st.error(f"Metadata file not found: {METADATA_FILE}")
    st.stop()


model = MobileNetV2(weights='imagenet', include_top=False, pooling='avg')


def get_embedding(img_path):
    try:
        img = keras_image.load_img(img_path, target_size=(224, 224))
        img_array = keras_image.img_to_array(img)
        img_array = np.expand_dims(img_array, axis=0)
        img_array = preprocess_input(img_array)
        emb = model.predict(img_array, verbose=0)
        return emb.flatten()
    except Exception as e:
        st.error(f"Error processing image {img_path}: {e}")
        return None

@st.cache_resource
def load_embeddings():
    product_embeddings = []
    product_images = []

    for _, row in metadata.iterrows():
        img_filename = f"{row['id']}.jpg"
        img_path = os.path.join(PRODUCT_FOLDER, img_filename)
        if os.path.exists(img_path):
            emb = get_embedding(img_path)
            if emb is not None:
                product_embeddings.append(emb)
                product_images.append({
                    "path": img_path,
                    "name": row.get("productDisplayName", "Unknown"),
                    "category": row.get("masterCategory", "Unknown"),
                    "subcategory": row.get("subCategory", "Unknown"),
                    "color": row.get("baseColour", "Unknown"),
                })
    return np.array(product_embeddings), product_images


product_embeddings, product_images = load_embeddings()


st.title("👗 Visual Product Matcher")

upload_option = st.radio("Choose upload method:", ["Upload File", "Enter Image URL"])

uploaded_path = None
if upload_option == "Upload File":
    uploaded_file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])
    if uploaded_file is not None:
        img = Image.open(uploaded_file)
        st.image(img, caption="Uploaded Image", use_column_width=True)
        with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp:
            img.save(tmp.name)
            uploaded_path = tmp.name

elif upload_option == "Enter Image URL":
    url = st.text_input("Paste Image URL")
    if url:
        try:
            with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp:
                urllib.request.urlretrieve(url, tmp.name)
                uploaded_path = tmp.name
                st.image(Image.open(uploaded_path), caption="Uploaded Image", use_column_width=True)
        except Exception as e:
            st.error(f"Could not load image from URL: {e}")


st.sidebar.header("🔎 Filters")
filter_category = st.sidebar.selectbox("Filter by Category", ["All"] + sorted(metadata["masterCategory"].dropna().unique()))
filter_color = st.sidebar.selectbox("Filter by Color", ["All"] + sorted(metadata["baseColour"].dropna().unique()))
top_n = st.sidebar.slider("Number of Results", 1, 10, 5)


if uploaded_path:
    st.info("Finding similar products...")
    upload_emb = get_embedding(uploaded_path).reshape(1, -1)
    similarities = cosine_similarity(upload_emb, product_embeddings)[0]

    ranked_idx = np.argsort(similarities)[::-1]

    results = []
    for idx in ranked_idx:
        item = product_images[idx]
        if (filter_category == "All" or item["category"] == filter_category) and \
           (filter_color == "All" or item["color"] == filter_color):
            results.append((item, similarities[idx]))
        if len(results) >= top_n:
            break

    if results:
        st.subheader("🎯 Similar Products")
        cols = st.columns(3)
        for i, (item, score) in enumerate(results):
            with cols[i % 3]:
                st.image(item["path"], caption=f"{item['name']} ({item['category']})\nScore: {score:.2f}", use_column_width=True)
    else:
        st.warning("No products match your filters.")

st.markdown("---")
st.markdown("✅ Built with Streamlit | 🚀 Visual Product Matcher Demo")
