from pathlib import Path

base_dir = Path.cwd()

config_toml_content = """[theme]
base = "dark"
primaryColor = "#7C6CF6"
backgroundColor = "#0B0D14"
secondaryBackgroundColor = "#151926"
textColor = "#E8EAF2"
baseRadius = "12px"
"""

FISH_CLASSES = [
    "Black Sea Sprat", "Gilt Head Bream", "Horse Mackerel",
    "Red Mullet", "Red Sea Bream", "Sea Bass",
    "Shrimp", "Striped Red Mullet", "Trout"
]

FRUITS_CLASSES = [
    "apple", "banana", "beetroot", "bell pepper", "cabbage", "capsicum",
    "carrot", "cauliflower", "chilli pepper", "corn", "cucumber", "eggplant",
    "garlic", "ginger", "grapes", "jalepeno", "kiwi", "lemon", "lettuce",
    "mango", "onion", "orange", "paprika", "pear", "peas", "pineapple",
    "pomegranate", "potato", "raddish", "soy beans", "spinach", "sweetcorn",
    "sweetpotato", "tomato", "turnip", "watermelon"
]

RICE_CLASSES = ["Arborio", "Basmati", "Ipsala", "Jasmine", "Karacadag"]

apps_metadata = [
    ("fish_cnn", "fish_cnn.keras", "🐟", "Balık Türleri Sınıflandırma", "Custom CNN", "#38BDF8", "classification", FISH_CLASSES),
    ("fish_tl", "fish_tl.keras", "🐟", "Balık Türleri Sınıflandırma", "Transfer Learning (ResNet50)", "#38BDF8", "classification", FISH_CLASSES),
    ("fruit_veg_cnn", "fruit_veg_cnn.keras", "🍎", "Meyve ve Sebze Sınıflandırma", "Custom CNN", "#FB7185", "classification", FRUITS_CLASSES),
    ("fruit_veg_tl", "fruit_veg_tl.keras", "🍎", "Meyve ve Sebze Sınıflandırma", "Transfer Learning (Xception)", "#FB7185", "classification", FRUITS_CLASSES),
    ("rice_cnn", "rice_cnn.keras", "🌾", "Pirinç Çeşitleri Sınıflandırma", "Custom CNN", "#FBBF24", "classification", RICE_CLASSES),
    ("rice_tl", "rice_tl.keras", "🌾", "Pirinç Çeşitleri Sınıflandırma", "Transfer Learning (VGG16)", "#FBBF24", "classification", RICE_CLASSES),
    ("berkeley_cnn", "berkeley_cnn.keras", "✨", "Gürültü Giderme (Denoising)", "Custom CNN (AutoEncoder)", "#34D399", "denoising", None),
    ("berkeley_tl", "berkeley_tl.keras", "✨", "Gürültü Giderme (Denoising)", "Transfer Learning (VGG16 AutoEncoder)", "#34D399", "denoising", None),
]

github_svg_b64 = "PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHdpZHRoPSIxNiIgaGVpZ2h0PSIxNiIgdmlld0JveD0iMCAwIDE2IDE2IiBmaWxsPSIjZmZmZmZmIj48cGF0aCBkPSJNOCAwQzMuNTggMCAwIDMuNTggMCA4YzAgMy41NCAyLjI5IDYuNTMgNS40NyA3LjU5LjQuMDcuNTUtLjE3LjU1LS4zOCAwLS4xOS0uMDEtLjgyLS4wMS0xLjQ5LTIuMDEuMzctMi41My0uNDktMi42OS0uOTQtLjA5LS4yMy0uNDgtLjk0LS44Mi0xLjEzLS4yOC0uMTUtLjY4LS41Mi0uMDEtLjUzLjYzLS4wMSAxLjA4LjU4IDEuMjMuODIuNzIgMS4yMSAxLjg3Ljg3IDIuMzMuNjYuMDctLjUyLjI4LS44Ny41MS0xLjA3LTEuNzgtLjItMy42NC0uODktMy42NC0zLjk1IDAtLjg3LjMxLTEuNTkuODItMi4xNS0uMDgtLjItLjM2LTEuMDIuMDgtMi4xMiAwIDAgLjY3LS4yMSAyLjIuODIuNjQtLjE4IDEuMzItLjI3IDItLjI3LjY4IDAgMS4zNi4wOSAyIC4yNyAxLjUzLTEuMDQgMi4yLS44MiAyLjItLjgyLjQ0IDEuMS4xNiAxLjkyLjA4IDIuMTIuNTEuNTYgLjgyIDEuMjcgLjgyIDIuMTUgMCAzLjA3LTEuODcgMy43NS0zLjY1IDMuOTUuMjkuMjUuNTQuNzMuNTQgMS40OCAwIDEuMDctLjAxIDEuOTMtLjAxIDIuMiAwIC4yMS4xNS40Ni41NS4zOEE4LjAxMyA4LjAxMyAwIDAwMTYgOGMwLTQuNDItMy41OC04LTgtOHoiLz48L3N2Zz4="

app_template = '''import base64
import html
import io
import time
from pathlib import Path

import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image

st.set_page_config(page_title = "__TITLE__ - __ARCH_LABEL__", page_icon = "__ICON__", layout = "wide")

MODEL_FILE = "__MODEL_FILE__"
ARCH_LABEL = "__ARCH_LABEL__"
ACCENT = "__ACCENT__"
TASK_TYPE = "__TASK_TYPE__"
CLASS_NAMES = __CLASS_NAMES__

st.html(f"""
<style>
header[data-testid="stHeader"] {{
    background: transparent !important;
    height: 1rem !important;
}}
#MainMenu, footer, [data-testid="stToolbar"] {{
    visibility: hidden !important;
}}
.block-container {{
    max-width: 1020px;
    padding-top: 1.8rem !important;
    display: flex !important;
    flex-direction: column !important;
    min-height: 97vh !important;
    padding-bottom: 0 !important;
}}
.block-container > div:last-child {{
    margin-top: auto !important;
}}
.hero {{
    padding: 16px 20px;
    border-radius: 16px;
    text-align: center;
    border: 1px solid #262B3D;
    background:
        radial-gradient(circle at 85% 0%, rgba(124,108,246,.32), transparent 50%),
        radial-gradient(circle at 10% 100%, rgba(56,189,248,.16), transparent 50%),
        #121522;
}}
.hero h1 {{
    font-size: clamp(21px, 2.8vw, 27px);
    margin: 0;
    color: #fff;
    letter-spacing: -0.01em;
}}
.hero p {{
    color: #A9B0C5;
    font-size: 13.5px;
    margin: 5px auto 0;
}}
.top-divider {{
    width: 100%;
    height: 1px;
    background-color: #262936;
    margin: 20px 0 22px 0;
}}
[data-testid="stHorizontalBlock"] {{
    align-items: stretch !important;
}}
[data-testid="stColumn"] > div {{
    height: 100% !important;
}}
[data-testid="stFileUploaderDropzone"] {{
    box-sizing: border-box !important;
    height: 200px !important;
    min-height: 200px !important;
    display: flex !important;
    flex-direction: column !important;
    justify-content: center !important;
    align-items: center !important;
    text-align: center !important;
    gap: 8px !important;
    padding: 16px !important;
    border: 1.5px dashed #3A415C !important;
    border-radius: 14px !important;
    background: #121522 !important;
}}
[data-testid="stFileUploaderDropzone"] > * {{
    flex: 0 0 auto !important;
    margin: 0 !important;
}}
[data-testid="stFileUploaderDropzone"]::before {{
    content: "🖼️ Sürükleyip bırakın veya seçin";
    font-size: 13.5px;
    font-weight: 500;
    color: #C4CADB;
    margin-bottom: 2px;
}}
[data-testid="stFileUploaderDropzoneInstructions"] {{
    width: 100% !important;
    display: flex !important;
    flex-direction: column !important;
    align-items: center !important;
    justify-content: center !important;
    text-align: center !important;
}}
[data-testid="stFileUploaderDropzoneInstructions"] small,
[data-testid="stFileUploaderDropzoneInstructions"] span,
[data-testid="stFileUploaderDropzoneInstructions"] > div {{
    width: 100% !important;
    display: block !important;
    text-align: center !important;
    font-size: 11.5px !important;
    color: #8b92a5 !important;
}}
.empty-state {{
    box-sizing: border-box;
    height: 200px;
    min-height: 200px;
    width: 100%;
    display: flex;
    align-items: center;
    justify-content: center;
    padding: 20px;
    border: 1.5px dashed #3A415C;
    border-radius: 14px;
    background: #121522;
    color: #A9B0C5;
    text-align: center;
}}
.empty-state p {{
    margin: 0;
    font-size: 14px;
}}
.preview-box {{
    text-align: center;
}}
.preview-box img {{
    width: 100%;
    height: 205px;
    object-fit: contain;
    border-radius: 12px;
    background: #0B0D14;
}}
.preview-meta {{
    font-size: 12px;
    color: #9AA1B7;
    margin-top: 6px;
}}
.result {{
    border-radius: 14px;
    padding: 15px 18px;
    margin-bottom: 14px;
    border: 1px solid color-mix(in srgb, {ACCENT} 45%, transparent);
    background: color-mix(in srgb, {ACCENT} 10%, #121522);
}}
.result-head {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin-bottom: 4px;
}}
.result small {{ color: #A9B0C5; font-size: 13px; }}
.result .label {{ font-size: 22px; font-weight: 800; color: #fff; text-transform: capitalize; }}
.result .conf {{ color: {ACCENT}; font-weight: 600; font-size: 14px; }}
.denoise-bar {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 10px 16px;
    margin-bottom: 12px;
    border-radius: 12px;
    border: 1px solid #262B3D;
    background: #121522;
    font-size: 13px;
    color: #A9B0C5;
}}
.time {{
    font-size: 12.5px;
    font-weight: 700;
    color: #E8EAF2;
    background: #232839;
    border-radius: 99px;
    padding: 3px 10px;
}}
.bar-row {{ margin-bottom: 10px; }}
.bar-head {{ display: flex; justify-content: space-between; font-size: 13.5px; margin-bottom: 4px; text-transform: capitalize; }}
.bar {{ height: 7px; background: #232839; border-radius: 99px; overflow: hidden; }}
.bar div {{ height: 100%; background: {ACCENT}; border-radius: 99px; }}
[data-stale="true"] {{ display: none !important; opacity: 0 !important; }}
.footer-wrapper {{ width: 100%; padding-top: 28px; }}
.footer-thin-line {{ width: 100%; height: 1px; background-color: #262936; margin: 0; }}
.footer-body {{
    padding: 22px 0;
    display: flex;
    justify-content: center;
    align-items: center;
    gap: 10px;
    font-size: 13px;
    color: #8b92a5;
    line-height: 1;
}}
.github-pill {{
    display: inline-flex;
    align-items: center;
    gap: 8px;
    background-color: #16181f;
    border: 1px solid #2d313e;
    border-radius: 999px;
    padding: 5px 14px;
    color: #e2e6f0 !important;
    text-decoration: none !important;
    font-weight: 500;
    font-size: 13px;
}}
.github-pill:hover {{ border-color: #6366f1; background-color: #1e212b; color: #ffffff !important; }}
.github-pill img {{ width: 15px; height: 15px; display: block; }}
</style>
""")
'''

app_template += '''
@st.cache_resource(show_spinner = "Model yükleniyor...")
def load_model():
    model_path = Path(__file__).resolve().parent / MODEL_FILE
    model = tf.keras.models.load_model(str(model_path), safe_mode = False)
    model.predict(np.zeros((1, 128, 128, 3), dtype = "float32"), verbose = 0)
    return model

def to_data_uri(image):
    buffer = io.BytesIO()
    image.save(buffer, format = "PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()

st.session_state.setdefault("uploaded_bytes", None)
st.session_state.setdefault("uploader_ver", 0)

def on_file_change():
    key = f"uploader_{st.session_state.uploader_ver}"
    file_obj = st.session_state.get(key)
    if file_obj is not None:
        st.session_state.uploaded_bytes = (file_obj.name, file_obj.getvalue())
        st.session_state.uploader_ver += 1

def reset_file():
    st.session_state.uploaded_bytes = None
    st.session_state.uploader_ver += 1

st.html("""
<div class="hero">
    <h1>__ICON__ __TITLE__</h1>
    <p>Mimari: <b>__ARCH_LABEL__</b> • Görselinizi yükleyerek canlı analiz sonucunu inceleyin.</p>
</div>
<div class="top-divider"></div>
""")

model = load_model()

workspace = st.empty()

with workspace.container():
    col_left, col_right = st.columns([1, 2.2], gap = "medium")

    with col_left:
        if st.session_state.uploaded_bytes is None:
            st.file_uploader(
                "Görsel seçin",
                type = ["jpg", "jpeg", "png"],
                key = f"uploader_{st.session_state.uploader_ver}",
                on_change = on_file_change,
                label_visibility = "collapsed"
            )
            raw_image = None
        else:
            fname, fbytes = st.session_state.uploaded_bytes
            raw_image = Image.open(io.BytesIO(fbytes)).convert("RGB")
            thumb = raw_image.copy()
            thumb.thumbnail((500, 500))
            with st.container(border = True):
                st.html(
                    f'<div class="preview-box">'
                    f'<img src="{to_data_uri(thumb)}" alt="Görsel">'
                    f'<div class="preview-meta">{html.escape(fname)} ({raw_image.width}×{raw_image.height} px)</div>'
                    f'</div>'
                )
                st.button("🔄 Görseli değiştir", on_click = reset_file, width = "stretch")

            if TASK_TYPE == "denoising":
                noise_level = st.slider("Gürültü Seviyesi (Noise Factor)", 0.05, 0.50, 0.25, 0.05)

    with col_right:
        if raw_image is None:
            st.html('<div class="empty-state"><p>🖼️ Sonuçları görmek için sol taraftan bir görsel yükleyin.</p></div>')
        else:
            resized = raw_image.resize((128, 128))
            img_array = np.array(resized, dtype = "float32") / 255.0

            if TASK_TYPE == "classification":
                start = time.perf_counter()
                preds = model.predict(np.expand_dims(img_array, axis = 0), verbose = 0)[0]
                elapsed_ms = (time.perf_counter() - start) * 1000
                time_str = f"{elapsed_ms:.0f} ms" if elapsed_ms < 1000 else f"{elapsed_ms / 1000:.2f} sn"

                top_idx = int(np.argmax(preds))
                pred_label = html.escape(CLASS_NAMES[top_idx])
                conf = float(preds[top_idx]) * 100

                top_4 = np.argsort(preds)[::-1][:4]
                bars_html = "".join(
                    f'<div class="bar-row"><div class="bar-head"><span>{html.escape(CLASS_NAMES[i])}</span><span>%{float(preds[i])*100:.2f}</span></div>'
                    f'<div class="bar"><div style="width:{np.clip(float(preds[i])*100, 0, 100):.2f}%"></div></div></div>'
                    for i in top_4
                )

                with st.container(border = True):
                    st.html(f"""
                    <div class="result">
                        <div class="result-head">
                            <small>{ARCH_LABEL}</small>
                            <span class="time">⏱ {time_str}</span>
                        </div>
                        <div class="label">{pred_label}</div>
                        <div class="conf">Güven skoru: %{conf:.2f}</div>
                    </div>
                    {bars_html}
                    """)
            else:
                rng = np.random.default_rng(42)
                noisy = np.clip(img_array + noise_level * rng.normal(size = img_array.shape), 0.0, 1.0).astype("float32")
                start = time.perf_counter()
                output = np.clip(model.predict(np.expand_dims(noisy, axis = 0), verbose = 0)[0], 0.0, 1.0)
                elapsed_ms = (time.perf_counter() - start) * 1000
                time_str = f"{elapsed_ms:.0f} ms" if elapsed_ms < 1000 else f"{elapsed_ms / 1000:.2f} sn"

                noisy_pil = Image.fromarray((noisy * 255).round().astype("uint8"))
                clean_pil = Image.fromarray((output * 255).round().astype("uint8"))

                with st.container(border = True):
                    st.html(f"""
                    <div class="result" style="padding: 11px 16px; margin-bottom: 10px;">
                        <div class="result-head" style="margin-bottom: 0;">
                            <small style="font-weight: 600; color: #E8EAF2;">{ARCH_LABEL}</small>
                            <span class="time">⏱ {time_str}</span>
                        </div>
                    </div>
                    """)
                    c1, c2 = st.columns(2)
                    with c1:
                        st.image(noisy_pil, caption = "Gürültülü Girdi", width = "stretch")
                    with c2:
                        st.image(clean_pil, caption = "Temizlenmiş Çıktı", width = "stretch")

st.html("""
<div class="footer-wrapper">
    <div class="footer-thin-line"></div>
    <div class="footer-body">
        <span>© 2026 Mustafa Can Seyhan. All rights reserved.</span>
        <span>•</span>
        <a href="https://github.com/mustafa-can-s-tech" target="_blank" class="github-pill">
            <img src="data:image/svg+xml;base64,__GITHUB_SVG__" alt="GitHub">
            <span>mustafa-can-s-tech</span>
        </a>
    </div>
</div>
""")
'''

for folder, model_file, icon, title, arch_label, accent_color, task_type, class_list in apps_metadata:
    folder_path = base_dir / folder
    if not folder_path.exists():
        continue

    streamlit_dir = folder_path / ".streamlit"
    streamlit_dir.mkdir(exist_ok = True)
    (streamlit_dir / "config.toml").write_text(config_toml_content, encoding = "utf-8")

    final_code = (
        app_template
        .replace("__ICON__", icon)
        .replace("__TITLE__", title)
        .replace("__ARCH_LABEL__", arch_label)
        .replace("__MODEL_FILE__", model_file)
        .replace("__ACCENT__", accent_color)
        .replace("__TASK_TYPE__", task_type)
        .replace("__CLASS_NAMES__", repr(class_list))
        .replace("__GITHUB_SVG__", github_svg_b64)
    )

    (folder_path / "app.py").write_text(final_code, encoding = "utf-8")
    print(f"Güncellendi: {folder}/app.py ve {folder}/.streamlit/config.toml")

