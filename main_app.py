import base64
import html
import io
import random
import time
from pathlib import Path

import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image
from huggingface_hub import hf_hub_download


st.set_page_config(
    page_title="4th Qube Vision Laboratory",
    page_icon="🔬",
    layout="wide"
)


# ---------------- Sabitler ----------------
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

HF_REPO_ID = "mustafa-can-s-tech/4th-qube-vision-laboratory-cnn-tl"

MODEL_PATHS = {
    ("fish", "Custom CNN"): ("fish_cnn/fish_cnn.keras", "fish_cnn.keras"),
    ("fish", "Transfer Learning"): ("fish_tl/fish_tl.keras", "fish_tl.keras"),
    ("fruits", "Custom CNN"): ("fruit_veg_cnn/fruit_veg_cnn.keras", "fruit_veg_cnn.keras"),
    ("fruits", "Transfer Learning"): ("fruit_veg_tl/fruit_veg_tl.keras", "fruit_veg_tl.keras"),
    ("rice", "Custom CNN"): ("rice_cnn/rice_cnn.keras", "rice_cnn.keras"),
    ("rice", "Transfer Learning"): ("rice_tl/rice_tl.keras", "rice_tl.keras"),
    ("berkeley", "Custom CNN"): ("berkeley_cnn/berkeley_cnn.keras", "berkeley_cnn.keras"),
    ("berkeley", "Transfer Learning"): ("berkeley_tl/berkeley_tl.keras", "berkeley_tl.keras")
}


ARCHITECTURES = ["Custom CNN", "Transfer Learning"]
COMPARE = "İkisini Karşılaştır (Side-by-Side)"

DOMAINS = {
    "fish": {
        "icon": "🐟",
        "title": "Balık Türleri",
        "tag": "9 sınıf",
        "desc": "Deniz ürünü görsellerinden türü tanımlar.",
        "color": "#38BDF8",
        "classes": FISH_CLASSES
    },
    "fruits": {
        "icon": "🍎",
        "title": "Meyve ve Sebze",
        "tag": "36 sınıf",
        "desc": "Taze meyve ve sebze çeşitlerini sınıflandırır.",
        "color": "#FB7185",
        "classes": FRUITS_CLASSES
    },
    "rice": {
        "icon": "🌾",
        "title": "Pirinç Çeşitleri",
        "tag": "5 sınıf",
        "desc": "Pirinç tanesi çeşitlerini birbirinden ayırır.",
        "color": "#FBBF24",
        "classes": RICE_CLASSES
    },
    "berkeley": {
        "icon": "✨",
        "title": "Gürültü Giderme",
        "tag": "AutoEncoder",
        "desc": "Doğal sahne görsellerindeki gürültüyü temizler.",
        "color": "#34D399",
        "classes": None
    }
}

APP_DIR = Path(__file__).resolve().parent

# Örnek görseller yerel veri seti klasörlerinde aranır.
SAMPLE_DIRS = {
    "fish": [
        APP_DIR / "NA_Fish_Dataset",
        APP_DIR / "data" / "NA_Fish_Dataset",
        Path.cwd() / "NA_Fish_Dataset",
        Path.cwd() / "data" / "NA_Fish_Dataset"
    ],
    "fruits": [
        APP_DIR / "Fruits_And_Vegetables" / "train",
        APP_DIR / "Fruits_And_Vegetables",
        APP_DIR / "data" / "Fruits_And_Vegetables" / "train",
        Path.cwd() / "Fruits_And_Vegetables" / "train",
        Path.cwd() / "Fruits_And_Vegetables"
    ],
    "rice": [
        APP_DIR / "Rice_Image_Dataset",
        APP_DIR / "data" / "Rice_Image_Dataset",
        Path.cwd() / "Rice_Image_Dataset",
        Path.cwd() / "data" / "Rice_Image_Dataset"
    ],
    "berkeley": [
        APP_DIR / "Berkeley_Images" / "train",
        APP_DIR / "Berkeley_Images",
        APP_DIR / "data" / "Berkeley_Images" / "train",
        Path.cwd() / "Berkeley_Images" / "train",
        Path.cwd() / "Berkeley_Images"
    ]
}

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}

st.session_state.setdefault("selected_domain", None)


# ---------------- Stil ----------------
card_css = "".join(
    f"""
    .st-key-card_{key} {{ --accent: {domain_info["color"]}; }}
    """
    for key, domain_info in DOMAINS.items()
)

selected_domain = st.session_state.selected_domain

active_card_css = ""
if selected_domain in DOMAINS:
    active_card_css = f"""
    .st-key-card_{selected_domain},
    .st-key-card_{selected_domain}:hover {{
        position: relative;
        overflow: hidden;
        border: 1.5px solid #ff4b4b !important;
        background:
            radial-gradient(circle at 50% 0%, rgba(255, 75, 75, .10), transparent 70%),
            #121522 !important;
        box-shadow: 0 0 20px rgba(255, 75, 75, 0.18) !important;
    }}
    .st-key-card_{selected_domain}::before {{
        content: "";
        position: absolute;
        top: 0;
        left: 18px;
        right: 18px;
        height: 2px;
        border-radius: 0 0 8px 8px;
        background: #ff4b4b;
        box-shadow: 0 0 12px rgba(255, 75, 75, .55);
        pointer-events: none;
    }}
    """

st.html(f"""
<style>
{card_css}

.block-container {{
    max-width: 1180px;
    padding-top: 4rem;
    padding-bottom: 45vh;
}}

.hero {{
    padding: 18px 20px;
    border-radius: 16px;
    text-align: center;
    border: 1px solid #262B3D;
    background:
        radial-gradient(circle at 85% 0%, rgba(124,108,246,.35), transparent 50%),
        radial-gradient(circle at 10% 100%, rgba(56,189,248,.18), transparent 50%),
        #121522;
}}

.hero h1 {{
    font-size: clamp(22px, 3vw, 30px);
    margin: 5px 0 0;
    padding: 0;
    letter-spacing: -.02em;
    color: #fff;
}}

.hero p {{
    color: #A9B0C5;
    font-size: 14px;
    margin: 4px auto 0;
}}

h3 {{
    font-size: 1.2rem !important;
    padding: .25rem 0 !important;
}}

[class*="st-key-card_"] {{
    position: relative;
    background: #121522;
    border: 1px solid #262B3D;
    border-radius: 16px;
    padding: 14px;
    transition: transform .2s, border-color .2s, box-shadow .2s;
}}

[class*="st-key-card_"]:hover {{
    transform: translateY(-4px);
    border-color: var(--accent);
    box-shadow: 0 14px 34px rgba(0,0,0,.35);
}}

{active_card_css}

.icon {{
    width: 40px;
    height: 40px;
    border-radius: 12px;
    font-size: 21px;
    display: flex;
    align-items: center;
    justify-content: center;
    background: color-mix(in srgb, var(--accent) 16%, transparent);
}}

.title {{
    font-size: 18px;
    font-weight: 700;
    color: #fff;
    margin: 8px 0 2px;
}}

.desc {{
    font-size: 14px;
    color: #9AA1B7;
    min-height: 42px;
    line-height: 1.5;
}}

.tag {{
    display: inline-block;
    font-size: 12px;
    font-weight: 600;
    color: var(--accent);
    border: 1px solid color-mix(in srgb, var(--accent) 40%, transparent);
    border-radius: 999px;
    padding: 3px 11px;
    margin-top: 4px;
}}

.result {{
    border-radius: 16px;
    padding: 14px 18px;
    margin-bottom: 12px;
    border: 1px solid color-mix(in srgb, var(--accent) 45%, transparent);
    background: color-mix(in srgb, var(--accent) 10%, #121522);
}}

.result small {{
    color: #A9B0C5;
    font-size: 13px;
}}

.result .label {{
    font-size: 24px;
    font-weight: 800;
    color: #fff;
    text-transform: capitalize;
}}

.result .conf {{
    color: var(--accent);
    font-weight: 600;
}}

.result-head {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    flex-wrap: wrap;
    margin-bottom: 5px;
}}

.bar-row {{
    margin-bottom: 10px;
}}

.prediction-heading {{
    color: #A9B0C5;
    font-size: 13px;
    font-weight: 700;
    margin: 2px 0 10px;
}}

.time {{
    display: inline-block;
    font-size: 13px;
    font-weight: 700;
    color: #E8EAF2;
    background: #232839;
    border-radius: 99px;
    padding: 3px 10px;
    white-space: nowrap;
}}

.model-card-head {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    flex-wrap: wrap;
    margin-bottom: 10px;
}}

.preview {{
    text-align: center;
}}

.preview img {{
    width: 100%;
    max-height: 230px;
    object-fit: contain;
    border-radius: 12px;
    background: #0B0D14;
}}

.preview .name {{
    font-size: 14px;
    font-weight: 600;
    margin-top: 6px;
    overflow: hidden;
    white-space: nowrap;
    text-overflow: ellipsis;
}}

.preview .meta {{
    font-size: 12px;
    color: #9AA1B7;
}}

[data-testid="stFileUploaderDropzone"] > * {{
    flex: 0 0 auto !important;
    margin: 0 !important;
}}

[data-testid="stFileUploaderDropzone"]::before {{
    content: "🖼️ Sürükleyip bırakın veya seçin";
    font-size: 14px;
    color: #A9B0C5;
}}

[data-testid="stMetricValue"] {{
    font-size: 1.5rem;
}}

[data-testid="stFileUploaderDropzone"] {{
    flex-direction: column;
    justify-content: center;
    align-items: center;
    text-align: center;
    gap: 10px;
    min-height: 190px;
    border: 1.5px dashed #3A415C;
}}

.bar-head {{
    display: flex;
    justify-content: space-between;
    font-size: 14px;
    margin-bottom: 6px;
    text-transform: capitalize;
}}

.bar {{
    height: 8px;
    background: #232839;
    border-radius: 99px;
    overflow: hidden;
}}

.bar div {{
    height: 100%;
    background: var(--accent);
    border-radius: 99px;
}}

#analysis-section {{
    scroll-margin-top: 70px;
}}

[data-testid="stImage"] img {{
    border-radius: 14px;
}}

/* Başlıklardaki otomatik anchor bağlantılarını gizle. */
[data-testid="stHeaderActionElements"] {{
    display: none !important;
}}

.stMarkdown a[href^="#"] {{
    display: none !important;
}}

/* Dosya yükleme alanı ile boş sonuç kartını aynı yükseklikte tut. */
[data-testid="stFileUploaderDropzone"] {{
    box-sizing: border-box;
    min-height: 190px;
}}

.empty-state {{
    min-height: 190px;
    width: 100%;
    box-sizing: border-box;
    display: flex;
    align-items: center;
    justify-content: center;
    padding: 20px;
    border: 1.5px dashed #3A415C;
    border-radius: 12px;
    background: #121522;
    color: #A9B0C5;
    text-align: center;
}}

.empty-state p {{
    margin: 0;
    font-size: 14px;
    line-height: 1.5;
}}

/* Streamlit'in yeniden çizim sırasında bıraktığı eski arayüz düğümlerini gizle. */
[data-stale="true"] {{
    display: none !important;
    opacity: 0 !important;
}}

/* Dosya yükleyici altındaki dosya türü/boyut bilgisini ortala. */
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
}}

/* Mimari seçim çubuğu satırın tamamına yayılır ve üç seçenek eşit genişlikte görünür. */
.st-key-architecture_bar [data-testid="stSegmentedControl"] {{
    width: 100% !important;
    max-width: 100% !important;
}}

.st-key-architecture_bar [data-testid="stSegmentedControl"] > div,
.st-key-architecture_bar [role="radiogroup"] {{
    display: flex !important;
    width: 100% !important;
    max-width: 100% !important;
}}

.st-key-architecture_bar [data-testid="stSegmentedControl"] button,
.st-key-architecture_bar [data-testid="stSegmentedControlOption"] {{
    flex: 1 1 0 !important;
    min-width: 0 !important;
    justify-content: center !important;
    text-align: center !important;
    white-space: normal !important;
}}

</style>
""")


# ---------------- Yardımcı fonksiyonlar ----------------
def format_inference_time(milliseconds):
    # 1000 ms altını ms, üstünü saniye olarak gösterir.
    if milliseconds < 1000:
        return f"{milliseconds:.0f} ms"

    return f"{milliseconds / 1000:.2f} sn"


@st.cache_resource(show_spinner="Model Hugging Face Hub'dan yükleniyor...")
def load_selected_model(domain, arch):
    local_rel, hf_filename = MODEL_PATHS[(domain, arch)]
    local_path = Path(local_rel)

    if not local_path.exists():
        app_relative_path = APP_DIR / local_path
        if app_relative_path.exists():
            local_path = app_relative_path

    if local_path.exists():
        resolved_path = str(local_path)
    else:
        resolved_path = hf_hub_download(repo_id=HF_REPO_ID, filename=hf_filename)

    model = tf.keras.models.load_model(resolved_path, safe_mode=False)
    model.predict(np.zeros((1, 128, 128, 3), dtype="float32"), verbose=0)
    return model


def run_model(domain, arch, img_array, runs=3):
    """Tahmini ve medyan predict() süresini ms cinsinden döndürür."""
    try:
        model = load_selected_model(domain, arch)
    except Exception as error:
        st.error(f"Model yüklenirken hata oluştu: {error}", icon="⚠️")
        return None

    batch = np.expand_dims(img_array, axis=0)
    times = []

    for _ in range(runs):
        start = time.perf_counter()
        output = model.predict(batch, verbose=0)[0]
        times.append((time.perf_counter() - start) * 1000)

    return output, float(np.median(times))


def select_domain(key):
    st.session_state.selected_domain = key
    st.session_state.scroll = True
    st.session_state.scroll_count = st.session_state.get("scroll_count", 0) + 1


def store_upload(domain, widget_key):
    uploaded_file = st.session_state.get(widget_key)

    if uploaded_file is not None:
        st.session_state[f"file_{domain}"] = (
            uploaded_file.name,
            uploaded_file.getvalue()
        )
        st.session_state[f"version_{domain}"] = st.session_state.get(
            f"version_{domain}", 0
        ) + 1


def clear_upload(domain):
    st.session_state.pop(f"file_{domain}", None)

    # Eski uploader widget anahtarlarını temizler.
    for widget_key in list(st.session_state.keys()):
        if widget_key.startswith(f"upload_{domain}_"):
            st.session_state.pop(widget_key, None)

    st.session_state[f"version_{domain}"] = st.session_state.get(
        f"version_{domain}", 0
    ) + 1


@st.cache_data(show_spinner=False)
def get_demo_image_paths(domain):
    # Veri seti klasörü yoksa boş liste döndürür ve demo butonu gizlenir.
    candidate_directories = SAMPLE_DIRS.get(domain, [])
    image_paths = []

    for directory in candidate_directories:
        if directory.exists() and directory.is_dir():
            image_paths.extend(
                str(file_path)
                for file_path in directory.rglob("*")
                if file_path.is_file()
                and file_path.suffix.lower() in IMAGE_EXTENSIONS
            )

            if image_paths:
                break

    return sorted(set(image_paths))


def store_demo_image(domain):
    demo_paths = get_demo_image_paths(domain)

    if not demo_paths:
        return

    selected_path = Path(random.choice(demo_paths))

    try:
        st.session_state[f"file_{domain}"] = (
            f"Örnek Görsel: {selected_path.name}",
            selected_path.read_bytes()
        )
        st.session_state[f"version_{domain}"] = st.session_state.get(
            f"version_{domain}", 0
        ) + 1

        # Önceki yükleyici anahtarlarını temizler.
        for widget_key in list(st.session_state.keys()):
            if widget_key.startswith(f"upload_{domain}_"):
                st.session_state.pop(widget_key, None)
    except OSError:
        st.session_state.pop(f"file_{domain}", None)


def to_data_uri(image):
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(
        buffer.getvalue()
    ).decode()


def array_to_image(array):
    array = np.clip(array, 0.0, 1.0)
    return Image.fromarray((array * 255).round().astype("uint8"))



def upload_panel(domain, panel_slot):
    """Yükleyici veya görsel önizlemesini aynı placeholder içinde gösterir."""
    stored = st.session_state.get(f"file_{domain}")
    demo_paths = get_demo_image_paths(domain)

    if stored is None:
        widget_key = f"upload_{domain}_{st.session_state.get(f'version_{domain}', 0)}"

        with panel_slot.container():
            st.file_uploader(
                "Görsel yükleyin",
                type=["jpg", "jpeg", "png"],
                key=widget_key,
                on_change=store_upload,
                args=(domain, widget_key),
                label_visibility="collapsed"
            )

            if demo_paths:
                st.button(
                    "🎲 Örnek Görsel İle Dene",
                    key=f"demo_{domain}",
                    on_click=store_demo_image,
                    args=(domain,),
                    width="stretch"
                )

        return None

    name, data = stored

    try:
        image = Image.open(io.BytesIO(data)).convert("RGB")
    except (OSError, ValueError):
        with panel_slot.container():
            st.error("Görsel okunamadı. Lütfen başka bir dosya deneyin.")
            st.button(
                "Başka görsel seç",
                on_click=clear_upload,
                args=(domain,),
                width="stretch"
            )
        return None

    thumb = image.copy()
    thumb.thumbnail((600, 600))

    with panel_slot.container():
        with st.container(border=True):
            st.html(
                f'<div class="preview">'
                f'<img src="{to_data_uri(thumb)}" alt="Yüklenen görsel">'
                f'<div class="name">{html.escape(name)}</div>'
                f'<div class="meta">{image.width}×{image.height} px '
                f'· model girdisi 128×128</div></div>'
            )

            st.button(
                "🔄 Görseli değiştir",
                on_click=clear_upload,
                args=(domain,),
                width="stretch"
            )

            if demo_paths:
                st.button(
                    "🎲 Başka Bir Örnek Görsel Dene",
                    key=f"demo_loaded_{domain}",
                    on_click=store_demo_image,
                    args=(domain,),
                    width="stretch"
                )

    return image.resize((128, 128))


def classification_card(domain, arch, img_array, result=None):
    info = DOMAINS[domain]

    if result is None:
        result = run_model(domain, arch, img_array)

    if result is None:
        return None

    predictions, milliseconds = result
    predictions = np.asarray(predictions).reshape(-1)

    top_index = int(np.argmax(predictions))
    predicted_label = html.escape(info["classes"][top_index])
    confidence = float(predictions[top_index])

    # En yüksek olasılığa sahip dört sınıfı başlıksız progress bar olarak gösterir.
    top_indices = np.argsort(predictions)[::-1][:4]
    prediction_bars = "".join(
        f'<div class="bar-row">'
        f'<div class="bar-head">'
        f'<span>{html.escape(info["classes"][index])}</span>'
        f'<span>%{float(predictions[index]) * 100:.2f}</span>'
        f'</div>'
        f'<div class="bar"><div style="width:{np.clip(float(predictions[index]) * 100, 0, 100):.2f}%"></div></div>'
        f'</div>'
        for index in top_indices
    )

    st.html(
        f'<div style="--accent:{info["color"]}">'
        f'<div class="result">'
        f'<div class="result-head">'
        f'<small>{html.escape(arch)}</small>'
        f'<span class="time">⏱ {format_inference_time(milliseconds)}</span>'
        f'</div>'
        f'<div class="label">{predicted_label}</div>'
        f'<div class="conf">Güven skoru: %{confidence * 100:.2f}</div>'
        f'</div>'
        f'{prediction_bars}'
        f'</div>'
    )

    return (
        info["classes"][top_index],
        milliseconds,
        confidence
    )


def show_classification(domain, mode, img_array):
    if mode != COMPARE:
        classification_card(domain, mode, img_array)
        return

    model_results = [
        run_model(domain, arch, img_array)
        for arch in ARCHITECTURES
    ]

    for column, arch, model_result in zip(
        st.columns(2), ARCHITECTURES, model_results
    ):
        with column:
            classification_card(
                domain,
                arch,
                img_array,
                result=model_result
            )


def compare_slider(before, after):
    """Sürüklenebilir önce/sonra görünümü."""
    st.iframe(
        f"""
        <style>
          body {{ margin: 0; font-family: sans-serif; color: #9AA1B7; }}
          .box {{
              position: relative;
              width: 100%;
              max-width: 230px;
              aspect-ratio: 1;
              margin: auto;
              border-radius: 12px;
              overflow: hidden;
          }}
          img {{ position: absolute; inset: 0; width: 100%; height: 100%; }}
          #top {{ clip-path: inset(0 50% 0 0); }}
          #line {{
              position: absolute;
              top: 0;
              bottom: 0;
              left: 50%;
              width: 2px;
              background: #fff;
          }}
          input {{
              position: absolute;
              inset: 0;
              width: 100%;
              height: 100%;
              margin: 0;
              opacity: 0;
              cursor: ew-resize;
          }}
          p {{
              display: flex;
              justify-content: space-between;
              font-size: 12px;
              max-width: 230px;
              margin: 6px auto 0;
          }}
        </style>
        <div class="box">
          <img src="{to_data_uri(array_to_image(after))}" alt="Model çıktısı">
          <img id="top" src="{to_data_uri(array_to_image(before))}" alt="Gürültülü girdi">
          <div id="line"></div>
          <input type="range" min="0" max="100" value="50" aria-label="Önce / sonra"
            oninput="document.getElementById('top').style.clipPath='inset(0 '+(100-this.value)+'% 0 0)';
                     document.getElementById('line').style.left=this.value+'%'">
        </div>
        <p><span>◀ Gürültülü</span><span>Temizlenmiş ▶</span></p>
        """,
        height=258
    )


def quality(reference, estimate):
    mse = float(np.mean((reference - estimate) ** 2))
    psnr = float("inf") if mse == 0 else 10 * np.log10(1.0 / mse)
    return psnr, mse


def denoising_card(arch, img_array, noisy, result=None):
    if result is None:
        result = run_model("berkeley", arch, noisy)

    if result is None:
        return None

    output = np.clip(result[0], 0.0, 1.0)

    # PSNR ve MSE hesaplamaları korunur; sonuç alanında gösterilmez.
    psnr_in, mse_in = quality(img_array, noisy)
    psnr_out, mse_out = quality(img_array, output)

    with st.container(border=True):
        st.html(
            f'<div class="model-card-head">'
            f'<b>{html.escape(arch)}</b>'
            f'<span class="time">⏱ {format_inference_time(result[1])}</span>'
            f'</div>'
        )

        compare_slider(noisy, output)

    return {
        "psnr_input": psnr_in,
        "mse_input": mse_in,
        "psnr": psnr_out,
        "mse": mse_out,
        "milliseconds": result[1]
    }


def show_denoising(mode, img_array, noise_level=0.25):
    # İki mimari aynı gürültülü girdi üzerinde karşılaştırılır.
    rng = np.random.default_rng(42)

    noisy = np.clip(
        img_array + noise_level * rng.normal(size=img_array.shape),
        0.0,
        1.0
    ).astype("float32")

    if mode == COMPARE:
        model_results = [
            run_model("berkeley", arch, noisy)
            for arch in ARCHITECTURES
        ]

        for column, arch, model_result in zip(
            st.columns(2), ARCHITECTURES, model_results
        ):
            with column:
                denoising_card(
                    arch,
                    img_array,
                    noisy,
                    result=model_result
                )
    else:
        denoising_card(mode, img_array, noisy)


# ---------------- Sayfa ----------------
st.html("""
<div class="hero">
    <h1>🔬 4th Qube Vision Laboratory</h1>
    <p>Bir analiz alanı seçin, görselinizi yükleyin ve Custom CNN ile
    Transfer Learning modellerinin sonuçlarını karşılaştırın.</p>
</div>
""")

st.divider()
st.subheader("1. Analiz alanını seçin", anchor=False)

for column, (key, domain_info) in zip(
    st.columns(4, gap="medium"),
    DOMAINS.items()
):
    with column, st.container(key=f"card_{key}"):
        st.html(
            f'<div class="icon">{domain_info["icon"]}</div>'
            f'<div class="title">{domain_info["title"]}</div>'
            f'<div class="desc">{domain_info["desc"]}</div>'
            f'<span class="tag">{domain_info["tag"]}</span>'
        )

        active = st.session_state.selected_domain == key

        st.button(
            "✓ Seçildi" if active else "Seç",
            key=f"btn_{key}",
            type="primary" if active else "secondary",
            width="stretch",
            on_click=select_domain,
            args=(key,)
        )

st.divider()
domain = st.session_state.selected_domain

if domain is None:
    st.info(
        "Başlamak için yukarıdaki kartlardan birini seçin.",
        icon="👆"
    )
else:
    info = DOMAINS[domain]

    # Model, görsel yükleme ve sonuç alanı tek placeholder içinde yeniden çizilir.
    main_workspace = st.empty()

    with main_workspace.container():
        st.html('<div id="analysis-section"></div>')
        st.subheader(
            f"2. {info['icon']} {info['title']}: model ve görsel",
            anchor=False
        )

        if st.session_state.pop("scroll", False):
            st.html(
                f"""
                <script>
                // {st.session_state.scroll_count}
                setTimeout(() => document.getElementById("analysis-section")
                    ?.scrollIntoView({{behavior: "smooth", block: "start"}}), 250);
                </script>
                """,
                unsafe_allow_javascript=True
            )

        # Mimari seçim çubuğu tek satırda ve tüm çalışma alanı genişliğindedir.
        with st.container(key="architecture_bar"):
            mode = st.segmented_control(
                "Mimari",
                ARCHITECTURES + [COMPARE],
                default=ARCHITECTURES[0],
                key="arch",
                required=True,
                label_visibility="collapsed",
                width="stretch"
            )

        input_col, result_col = st.columns([1, 2.4], gap="medium")

        with input_col:
            input_slot = st.empty()
            image = upload_panel(domain, input_slot)

            noise_level = 0.25

            if domain == "berkeley" and image is not None:
                noise_level = st.slider(
                    "Gürültü Seviyesi (Noise Factor)",
                    min_value=0.05,
                    max_value=0.50,
                    value=0.25,
                    step=0.05,
                    key="noise_level"
                )

        with result_col:
            result_slot = st.empty()

            # Boş durum ve model çıktısı aynı sonuç placeholder'ında dönüşümlü gösterilir.
            with result_slot.container():
                if image is None:
                    st.html(
                        '<div class="empty-state">'
                        '<p>🖼️ Sonuçları görmek için bir görsel yükleyin veya örnek görsel seçin.</p>'
                        '</div>'
                    )
                else:
                    img_array = np.array(image, dtype="float32") / 255.0

                    if info["classes"]:
                        show_classification(domain, mode, img_array)
                    else:
                        show_denoising(mode, img_array, noise_level)

st.html("""
<style>
.block-container {
    display: flex !important;
    flex-direction: column !important;
    min-height: 96vh !important;
    padding-bottom: 0 !important;
}
.block-container > div:last-child {
    margin-top: auto !important;
}
.footer-wrapper {
    width: 100%;
    padding-top: 36px;
}
.footer-thin-line {
    width: 100%;
    height: 1px;
    background-color: #262936;
    border: none;
    margin: 0;
}
.footer-body {
    padding: 26px 0;
    display: flex;
    justify-content: center;
    align-items: center;
    gap: 10px;
    font-size: 13px;
    color: #8b92a5;
    line-height: 1;
}
.github-pill {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    gap: 8px;
    background-color: #16181f;
    border: 1px solid #2d313e;
    border-radius: 999px;
    padding: 6px 14px;
    color: #e2e6f0 !important;
    text-decoration: none !important;
    font-weight: 500;
    font-size: 13px;
    line-height: 1;
    transition: all 0.2s ease;
}
.github-pill:hover {
    border-color: #6366f1;
    background-color: #1e212b;
    color: #ffffff !important;
}
.github-pill img {
    width: 16px;
    height: 16px;
    display: block;
}
</style>

<div class="footer-wrapper">
    <div class="footer-thin-line"></div>
    <div class="footer-body">
        <span>© 2026 Mustafa Can Seyhan. All rights reserved.</span>
        <span>•</span>
        <a href="https://github.com/mustafa-can-s-tech" target="_blank" class="github-pill">
            <img src="data:image/svg+xml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHdpZHRoPSIxNiIgaGVpZ2h0PSIxNiIgdmlld0JveD0iMCAwIDE2IDE2IiBmaWxsPSIjZmZmZmZmIj48cGF0aCBkPSJNOCAwQzMuNTggMCAwIDMuNTggMCA4YzAgMy41NCAyLjI5IDYuNTMgNS40NyA3LjU5LjQuMDcuNTUtLjE3LjU1LS4zOCAwLS4xOS0uMDEtLjgyLS4wMS0xLjQ5LTIuMDEuMzctMi41My0uNDktMi42OS0uOTQtLjA5LS4yMy0uNDgtLjk0LS44Mi0xLjEzLS4yOC0uMTUtLjY4LS41Mi0uMDEtLjUzLjYzLS4wMSAxLjA4LjU4IDEuMjMuODIuNzIgMS4yMSAxLjg3Ljg3IDIuMzMuNjYuMDctLjUyLjI4LS44Ny41MS0xLjA3LTEuNzgtLjItMy42NC0uODktMy42NC0zLjk1IDAtLjg3LjMxLTEuNTkuODItMi4xNS0uMDgtLjItLjM2LTEuMDIuMDgtMi4xMiAwIDAgLjY3LS4yMSAyLjIuODIuNjQtLjE4IDEuMzItLjI3IDItLjI3LjY4IDAgMS4zNi4wOSAyIC4yNyAxLjUzLTEuMDQgMi4yLS44MiAyLjItLjgyLjQ0IDEuMS4xNiAxLjkyLjA4IDIuMTIuNTEuNTYgLjgyIDEuMjcgLjgyIDIuMTUgMCAzLjA3LTEuODcgMy43NS0zLjY1IDMuOTUuMjkuMjUuNTQuNzMuNTQgMS40OCAwIDEuMDctLjAxIDEuOTMtLjAxIDIuMiAwIC4yMS4xNS40Ni41NS4zOEE4LjAxMyA4LjAxMyAwIDAwMTYgOGMwLTQuNDItMy41OC04LTgtOHoiLz48L3N2Zz4=" alt="GitHub">
            <span>mustafa-can-s-tech</span>
        </a>
    </div>
</div>
""")
