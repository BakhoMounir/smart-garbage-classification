# ============================================================
# SMART GARBAGE CLASSIFICATION — Streamlit Deployment
# Elsewedy University of Technology · Neural Networks & Deep Learning
# Models: 3-TL Ensemble + Flip TTA (97.87%), ConvNeXtTiny, MobileNetV2,
#         EfficientNetV2B0 & Custom 4-Block CNN (All CUDA GPU Trained)
# ============================================================

import streamlit as st
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from PIL import Image
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pathlib import Path
import os
import time

# ============================================================
# PAGE CONFIG
# ============================================================

st.set_page_config(
    page_title="Smart Garbage Classifier",
    page_icon="♻️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================================
# CUSTOM CSS — Clean dark industrial aesthetic
# ============================================================

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=DM+Sans:wght@300;400;500;600&display=swap');

    /* ── Base ── */
    html, body, [class*="css"] {
        font-family: 'DM Sans', sans-serif;
    }
    .stApp {
        background-color: #0f1117;
        color: #e8eaf0;
    }

    /* ── Header ── */
    .main-header {
        font-family: 'Space Mono', monospace;
        font-size: 2.4rem;
        font-weight: 700;
        color: #4ade80;
        letter-spacing: -1px;
        line-height: 1.1;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        font-family: 'DM Sans', sans-serif;
        font-size: 1rem;
        color: #6b7280;
        font-weight: 300;
        margin-bottom: 2rem;
    }

    /* ── Cards ── */
    .metric-card {
        background: #1a1d27;
        border: 1px solid #2d3142;
        border-radius: 12px;
        padding: 1.2rem 1.5rem;
        margin-bottom: 1rem;
    }
    .result-card {
        background: linear-gradient(135deg, #1a1d27 0%, #1e2235 100%);
        border: 1px solid #4ade80;
        border-radius: 16px;
        padding: 2rem;
        text-align: center;
        margin: 1rem 0;
    }
    .pred-class {
        font-family: 'Space Mono', monospace;
        font-size: 2.2rem;
        font-weight: 700;
        color: #4ade80;
        text-transform: uppercase;
        letter-spacing: 2px;
    }
    .pred-conf {
        font-size: 1.1rem;
        color: #9ca3af;
        margin-top: 0.3rem;
    }

    /* ── Sidebar ── */
    [data-testid="stSidebar"] {
        background-color: #13151f;
        border-right: 1px solid #2d3142;
    }
    [data-testid="stSidebar"] .stRadio label {
        font-family: 'DM Sans', sans-serif;
        color: #c9cdd8;
    }

    /* ── Upload zone ── */
    [data-testid="stFileUploader"] {
        background: #1a1d27;
        border: 2px dashed #2d3142;
        border-radius: 12px;
        padding: 1rem;
    }
    [data-testid="stFileUploader"]:hover {
        border-color: #4ade80;
    }

    /* ── Tab style ── */
    .stTabs [data-baseweb="tab-list"] {
        background-color: #1a1d27;
        border-radius: 10px;
        padding: 4px;
        gap: 4px;
    }
    .stTabs [data-baseweb="tab"] {
        background-color: transparent;
        color: #6b7280;
        border-radius: 8px;
        font-family: 'DM Sans', sans-serif;
        font-weight: 500;
    }
    .stTabs [aria-selected="true"] {
        background-color: #4ade80 !important;
        color: #0f1117 !important;
    }

    /* ── Divider ── */
    hr { border-color: #2d3142; }

    /* ── Section titles ── */
    .section-title {
        font-family: 'Space Mono', monospace;
        font-size: 0.75rem;
        color: #4ade80;
        letter-spacing: 3px;
        text-transform: uppercase;
        margin-bottom: 1rem;
        margin-top: 1.5rem;
    }

    /* ── Class badge ── */
    .class-badge {
        display: inline-block;
        background: #1e2235;
        border: 1px solid #2d3142;
        border-radius: 20px;
        padding: 4px 14px;
        font-family: 'Space Mono', monospace;
        font-size: 0.75rem;
        color: #9ca3af;
        margin: 3px;
    }

    /* ── Table style ── */
    .comparison-table {
        width: 100%;
        border-collapse: collapse;
        font-family: 'DM Sans', sans-serif;
        font-size: 0.9rem;
    }
    .comparison-table th {
        background: #1e2235;
        color: #4ade80;
        font-family: 'Space Mono', monospace;
        font-size: 0.75rem;
        letter-spacing: 1px;
        padding: 12px 16px;
        text-align: left;
        border-bottom: 2px solid #4ade80;
    }
    .comparison-table td {
        padding: 10px 16px;
        border-bottom: 1px solid #2d3142;
        color: #c9cdd8;
    }
    .comparison-table tr:hover td {
        background: #1a1d27;
    }
    .winner {
        color: #4ade80;
        font-weight: 600;
    }
</style>
""", unsafe_allow_html=True)

# ============================================================
# CONSTANTS
# ============================================================

CLASSES = ['clothes', 'glass', 'metal', 'paper', 'plastic']
IMG_SIZE = (128, 128)

CLASS_ICONS = {
    'clothes': '👕',
    'glass':   '🍶',
    'metal':   '🔩',
    'paper':   '📄',
    'plastic': '🧴'
}

CLASS_TIPS = {
    'clothes': 'Donate wearable clothes. Recycle damaged textiles at fabric bins.',
    'glass':   'Rinse glass before recycling. Separate by color if required.',
    'metal':   'Crush cans to save space. Remove food residue before recycling.',
    'paper':   'Keep paper dry. Flatten cardboard boxes before disposal.',
    'plastic': 'Check the recycling number. Rinse containers before recycling.'
}

# ============================================================
# MODEL LOADING — cached so it only loads once
# ============================================================

APP_DIR = Path(__file__).resolve().parent
MODEL_DIR = APP_DIR.parent / "model"

@st.cache_resource
def load_keras_by_name(filename: str):
    for candidate in [MODEL_DIR / filename, APP_DIR / filename, Path("model") / filename, Path(filename)]:
        if candidate.exists():
            try:
                return load_model(str(candidate), compile=False)
            except Exception:
                continue
    return None

def load_cnn_model():
    return load_keras_by_name("cnn_scratch_best.keras")

def load_tl_model():
    return load_keras_by_name("transfer_model_final.keras")

def load_eff_model():
    return load_keras_by_name("efficientnetv2b0_best.keras")

def load_cnx_model():
    return load_keras_by_name("convnext_tiny_best.keras")

# ============================================================
# PREDICTION FUNCTION
# ============================================================

def predict(model, image, model_type):
    """
    Preprocess image and run prediction.
    model_type: 'cnn', 'tl', 'eff', 'cnx', or 'ens'
    Returns: predicted class, confidence, all probabilities
    """
    img = image.resize(IMG_SIZE)
    base_rgb = np.array(img.convert('RGB')).astype(np.float32)

    if model_type == 'ens':
        # Soft-Voting Ensemble + Horizontal-Flip TTA (3-TL = 97.87% Test Acc; falls back to available TL models)
        flip_rgb = base_rgb[:, ::-1, :].copy()
        batch_raw = np.stack([base_rgb, flip_rgb], axis=0)
        batch_mob = preprocess_input(batch_raw.copy())
        preds = []
        for kind, m in model:
            inp = batch_mob if kind == 'tl' else batch_raw
            preds.append(m.predict(inp, verbose=0).mean(axis=0))
        probs = np.mean(preds, axis=0)
    else:
        img_array = base_rgb.copy()
        if model_type == 'tl':
            img_array = preprocess_input(img_array)
        elif model_type == 'cnn':
            img_array = img_array / 255.0
        img_array = np.expand_dims(img_array, axis=0)
        probs = model.predict(img_array, verbose=0)[0]

    pred_idx = np.argmax(probs)
    return CLASSES[pred_idx], float(probs[pred_idx]), probs

# ============================================================
# CONFIDENCE BAR CHART
# ============================================================

def plot_confidence_bars(probs, predicted_class):
    fig, ax = plt.subplots(figsize=(7, 3.5))
    fig.patch.set_facecolor('#1a1d27')
    ax.set_facecolor('#1a1d27')

    colors = ['#4ade80' if c == predicted_class else '#2d3142' for c in CLASSES]
    bars = ax.barh(CLASSES, probs * 100, color=colors,
                   edgecolor='#0f1117', height=0.55)

    for bar, prob in zip(bars, probs):
        ax.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height() / 2,
                f'{prob * 100:.1f}%', va='center', ha='left',
                color='#e8eaf0', fontsize=9, fontfamily='monospace')

    ax.set_xlim(0, 115)
    ax.set_xlabel('Confidence (%)', color='#6b7280', fontsize=9)
    ax.tick_params(colors='#9ca3af', labelsize=9)
    ax.spines[['top', 'right', 'bottom', 'left']].set_visible(False)
    ax.xaxis.set_visible(False)
    for spine in ax.spines.values():
        spine.set_edgecolor('#2d3142')

    plt.tight_layout()
    return fig

# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:
    st.markdown('<p class="main-header" style="font-size:1.4rem;">♻️ GarbageAI</p>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Smart Classification System</p>', unsafe_allow_html=True)
    st.markdown("---")

    st.markdown('<p class="section-title">Select Model</p>', unsafe_allow_html=True)
    model_choice = st.radio(
        "Select Model",
        options=[
            "3-TL Ensemble + TTA (97.87% ★)",
            "ConvNeXtTiny (94.93%)",
            "MobileNetV2 (94.67%)",
            "EfficientNetV2B0 (94.40%)",
            "CNN from Scratch (82.13%)",
        ],
        index=0,
        label_visibility="collapsed"
    )

    st.markdown("---")
    st.markdown('<p class="section-title">Classes</p>', unsafe_allow_html=True)
    for cls in CLASSES:
        st.markdown(f'<span class="class-badge">{CLASS_ICONS[cls]} {cls}</span>', unsafe_allow_html=True)

    st.markdown("---")
    st.markdown('<p class="section-title">Model Info</p>', unsafe_allow_html=True)
    if "Ensemble" in model_choice:
        st.markdown("""
        <div class="metric-card">
            <div style="color:#4ade80;font-family:monospace;font-size:0.8rem;">3-TL Ensemble + TTA ★</div>
            <div style="color:#9ca3af;font-size:0.8rem;margin-top:4px;">ConvNeXt + MobileNet + EffNet</div>
            <div style="color:#9ca3af;font-size:0.8rem;">Test Acc: 97.87% (8 err/375)</div>
            <div style="color:#9ca3af;font-size:0.8rem;">Macro AUC: 0.9977</div>
            <div style="color:#9ca3af;font-size:0.8rem;">Clothes & Paper: 100.0%</div>
        </div>
        """, unsafe_allow_html=True)
    elif "ConvNeXt" in model_choice:
        st.markdown("""
        <div class="metric-card">
            <div style="color:#4ade80;font-family:monospace;font-size:0.8rem;">ConvNeXtTiny ★</div>
            <div style="color:#9ca3af;font-size:0.8rem;margin-top:4px;">ViT-inspired pure CNN</div>
            <div style="color:#9ca3af;font-size:0.8rem;">Test Acc: 94.93%</div>
            <div style="color:#9ca3af;font-size:0.8rem;">Macro AUC: 0.9970</div>
            <div style="color:#9ca3af;font-size:0.8rem;">GPU Train: 2.9 min</div>
        </div>
        """, unsafe_allow_html=True)
    elif "EfficientNet" in model_choice:
        st.markdown("""
        <div class="metric-card">
            <div style="color:#4ade80;font-family:monospace;font-size:0.8rem;">EfficientNetV2B0</div>
            <div style="color:#9ca3af;font-size:0.8rem;margin-top:4px;">Compound-scaled MBConv</div>
            <div style="color:#9ca3af;font-size:0.8rem;">Test Acc: 94.40%</div>
            <div style="color:#9ca3af;font-size:0.8rem;">Macro AUC: 0.9961</div>
            <div style="color:#9ca3af;font-size:0.8rem;">GPU Train: 2.0 min</div>
        </div>
        """, unsafe_allow_html=True)
    elif "MobileNet" in model_choice:
        st.markdown("""
        <div class="metric-card">
            <div style="color:#4ade80;font-family:monospace;font-size:0.8rem;">MobileNetV2</div>
            <div style="color:#9ca3af;font-size:0.8rem;margin-top:4px;">Backbone: ImageNet weights</div>
            <div style="color:#9ca3af;font-size:0.8rem;">Test Acc: 94.67%</div>
            <div style="color:#9ca3af;font-size:0.8rem;">Macro AUC: 0.9962</div>
            <div style="color:#9ca3af;font-size:0.8rem;">GPU Train: 1.8 min</div>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown("""
        <div class="metric-card">
            <div style="color:#4ade80;font-family:monospace;font-size:0.8rem;">Custom CNN</div>
            <div style="color:#9ca3af;font-size:0.8rem;margin-top:4px;">4-block architecture</div>
            <div style="color:#9ca3af;font-size:0.8rem;">Test Acc: 82.13%</div>
            <div style="color:#9ca3af;font-size:0.8rem;">Macro AUC: 0.9782</div>
            <div style="color:#9ca3af;font-size:0.8rem;">GPU Train: 3.2 min</div>
        </div>
        """, unsafe_allow_html=True)

# ============================================================
# MAIN CONTENT — TABS
# ============================================================

st.markdown('<p class="main-header">Smart Garbage Classifier</p>', unsafe_allow_html=True)
st.markdown('<p class="sub-header">Upload a garbage image — get instant AI-powered classification</p>', unsafe_allow_html=True)

tab1, tab2, tab3 = st.tabs(["🔍  Classify Image", "📊  Model Comparison", "🗂️  Class Samples"])

# ============================================================
# TAB 1 — CLASSIFY IMAGE
# ============================================================

with tab1:
    col1, col2 = st.columns([1, 1], gap="large")

    with col1:
        st.markdown('<p class="section-title">Upload Image</p>', unsafe_allow_html=True)
        uploaded_file = st.file_uploader(
            "Drop an image here or click to browse",
            type=["jpg", "jpeg", "png", "webp"],
            label_visibility="collapsed"
        )

        if uploaded_file:
            image = Image.open(uploaded_file)
            st.image(image, caption="Uploaded Image", use_container_width=True)

    with col2:
        st.markdown('<p class="section-title">Prediction Result</p>', unsafe_allow_html=True)

        if uploaded_file:
            # Load the selected model
            ensemble_note = None
            with st.spinner("Loading model..."):
                if "Ensemble" in model_choice:
                    tl_models = [
                        (k, fn()) for k, fn in [
                            ('cnx', load_cnx_model),
                            ('tl', load_tl_model),
                            ('eff', load_eff_model),
                        ]
                    ]
                    available = [(k, m) for k, m in tl_models if m is not None]
                    model = available if len(available) >= 2 else None
                    if available and len(available) < 3:
                        ensemble_note = (
                            f"Running {len(available)}-TL Ensemble + Flip TTA "
                            "(place `convnext_tiny_best.keras` in `model/` for the full 3-TL 97.87% Ensemble)."
                        )
                    mtype = 'ens'
                elif "ConvNeXt" in model_choice:
                    model = load_cnx_model()
                    mtype = 'cnx'
                elif "EfficientNet" in model_choice:
                    model = load_eff_model()
                    mtype = 'eff'
                elif "MobileNet" in model_choice:
                    model = load_tl_model()
                    mtype = 'tl'
                else:
                    model = load_cnn_model()
                    mtype = 'cnn'

            if model is None:
                st.error("⚠️ Model file not found. Make sure the trained `.keras` files are in `model/` (e.g., `../model/`).")
            else:
                if ensemble_note:
                    st.caption(f"ℹ️ {ensemble_note}")
                with st.spinner("Classifying..."):
                    start = time.time()
                    pred_class, confidence, probs = predict(model, image, mtype)
                    elapsed = time.time() - start

                # ── Result card ────────────────────────────
                st.markdown(f"""
                <div class="result-card">
                    <div style="font-size:3rem;">{CLASS_ICONS[pred_class]}</div>
                    <div class="pred-class">{pred_class}</div>
                    <div class="pred-conf">Confidence: {confidence * 100:.2f}%</div>
                    <div style="color:#4b5563;font-size:0.75rem;margin-top:0.5rem;font-family:monospace;">
                        inference: {elapsed*1000:.0f}ms
                    </div>
                </div>
                """, unsafe_allow_html=True)

                # ── Recycling tip ──────────────────────────
                st.info(f"♻️ **Recycling Tip:** {CLASS_TIPS[pred_class]}")

                # ── Confidence bars ────────────────────────
                st.markdown('<p class="section-title">Confidence per Class</p>', unsafe_allow_html=True)
                fig = plot_confidence_bars(probs, pred_class)
                st.pyplot(fig)
                plt.close()

        else:
            st.markdown("""
            <div style="background:#1a1d27;border:1px dashed #2d3142;border-radius:12px;
                        padding:3rem;text-align:center;color:#4b5563;">
                <div style="font-size:2.5rem;">📂</div>
                <div style="font-family:monospace;font-size:0.85rem;margin-top:0.5rem;">
                    Upload an image to begin
                </div>
            </div>
            """, unsafe_allow_html=True)

# ============================================================
# TAB 2 — MODEL COMPARISON TABLE
# ============================================================

with tab2:
    st.markdown('<p class="section-title">4-Model CUDA GPU Benchmark (Held-Out Test Set, n = 375 · GTX 1650)</p>', unsafe_allow_html=True)

    st.markdown("""
    <table class="comparison-table">
        <thead>
            <tr>
                <th>Metric</th>
                <th>CNN Scratch</th>
                <th>EfficientNetV2B0</th>
                <th>MobileNetV2</th>
                <th>ConvNeXtTiny</th>
                <th>3-TL Ensemble + TTA ★</th>
            </tr>
        </thead>
        <tbody>
            <tr>
                <td>Test Accuracy</td>
                <td>82.13%</td>
                <td>94.40%</td>
                <td>94.67%</td>
                <td>94.93%</td>
                <td class="winner">97.87% ✓</td>
            </tr>
            <tr>
                <td>Weighted F1-Score</td>
                <td>81.97%</td>
                <td>94.40%</td>
                <td>94.62%</td>
                <td>94.95%</td>
                <td class="winner">97.85% ✓</td>
            </tr>
            <tr>
                <td>Macro ROC-AUC (OvR)</td>
                <td>0.9782</td>
                <td>0.9961</td>
                <td>0.9962</td>
                <td>0.9970</td>
                <td class="winner">0.9977 ✓</td>
            </tr>
            <tr>
                <td>Test Errors (of 375)</td>
                <td>67</td>
                <td>21</td>
                <td>20</td>
                <td>19</td>
                <td class="winner">8 ✓</td>
            </tr>
            <tr>
                <td>Clothes / Paper Acc</td>
                <td>86.7% / 97.3%</td>
                <td>98.7% / 94.7%</td>
                <td>100% / 96.0%</td>
                <td>98.7% / 98.7%</td>
                <td class="winner">100.0% / 100.0% ✓</td>
            </tr>
            <tr>
                <td>Metal / Plastic Acc</td>
                <td>86.7% / 73.3%</td>
                <td>94.7% / 94.7%</td>
                <td>98.7% / 93.3%</td>
                <td>93.3% / 94.7%</td>
                <td class="winner">98.7% / 98.7% ✓</td>
            </tr>
            <tr>
                <td>Glass Acc</td>
                <td>66.7%</td>
                <td>89.3%</td>
                <td>85.3%</td>
                <td>89.3%</td>
                <td class="winner">92.0% ✓</td>
            </tr>
            <tr>
                <td>Training Time (CUDA GPU)</td>
                <td>3.2 min</td>
                <td>2.0 min</td>
                <td class="winner">1.8 min ✓</td>
                <td>2.9 min</td>
                <td>0 min (Soft Vote)</td>
            </tr>
        </tbody>
    </table>
    """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Visual 4-model comparison charts ──────────────────
    st.markdown('<p class="section-title">Visual Comparison (All Models Trained on CUDA GPU)</p>', unsafe_allow_html=True)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.4))
    fig.patch.set_facecolor('#1a1d27')

    metrics     = ['Accuracy', 'Weighted F1', 'Macro AUC']
    cnn_scores  = [82.13, 81.97, 97.82]
    eff_scores  = [94.40, 94.40, 99.61]
    mob_scores  = [94.67, 94.62, 99.62]
    cnx_scores  = [94.93, 94.95, 99.70]
    ens_scores  = [97.87, 97.85, 99.77]

    x = np.arange(len(metrics))
    width = 0.16

    for ax in axes:
        ax.set_facecolor('#1a1d27')
        ax.spines[['top', 'right']].set_visible(False)
        ax.spines[['left', 'bottom']].set_edgecolor('#2d3142')
        ax.tick_params(colors='#9ca3af')
        ax.yaxis.label.set_color('#6b7280')

    series = [
        ('CNN Scratch',      cnn_scores, '#3b82f6'),
        ('EfficientNetV2B0', eff_scores, '#a855f7'),
        ('MobileNetV2',      mob_scores, '#f59e0b'),
        ('ConvNeXtTiny',     cnx_scores, '#14b8a6'),
        ('3-TL + TTA ★',     ens_scores, '#4ade80'),
    ]
    for idx, (lbl, vals, col) in enumerate(series):
        offset = (idx - 2.0) * width
        bars = axes[0].bar(x + offset, vals, width, label=lbl, color=col, alpha=0.90)
        for bar in bars:
            axes[0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.4,
                         f'{bar.get_height():.1f}', ha='center', va='bottom',
                         color='#c9cdd8', fontsize=6.5)

    axes[0].set_xticks(x)
    axes[0].set_xticklabels(metrics, color='#9ca3af', fontsize=8.5)
    axes[0].set_ylim(75, 105)
    axes[0].set_ylabel('Score (%)', color='#6b7280', fontsize=9)
    axes[0].set_title('Test Metrics Comparison (4 CUDA Models + Ensemble)', color='#e8eaf0', fontsize=10.5, fontweight='bold', pad=10)
    axes[0].legend(facecolor='#1a1d27', edgecolor='#2d3142',
                   labelcolor='#9ca3af', fontsize=7.2, ncol=2, loc='lower right')

    # Training time comparison (all on GTX 1650 CUDA GPU)
    models_names = ['CNN\nScratch', 'EfficientNetV2\nB0', 'MobileNetV2', 'ConvNeXtTiny']
    times        = [3.2, 2.0, 1.8, 2.9]
    bar_colors   = ['#3b82f6', '#a855f7', '#f59e0b', '#4ade80']
    tb = axes[1].bar(models_names, times, color=bar_colors, alpha=0.88, width=0.48)
    axes[1].set_title('CUDA GPU Training Time (GTX 1650, minutes)', color='#e8eaf0', fontsize=11, fontweight='bold', pad=10)
    axes[1].set_ylabel('Minutes', color='#6b7280', fontsize=9)
    axes[1].set_ylim(0, 4.0)
    for bar, val in zip(tb, times):
        axes[1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.08,
                     f'{val} min', ha='center', va='bottom',
                     color='#e8eaf0', fontsize=8.5, fontfamily='monospace')
    axes[1].tick_params(colors='#9ca3af', labelsize=8.5)

    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

# ============================================================
# TAB 3 — CLASS SAMPLES
# ============================================================

with tab3:
    st.markdown('<p class="section-title">About Each Class</p>', unsafe_allow_html=True)

    cols = st.columns(5)
    for i, cls in enumerate(CLASSES):
        with cols[i]:
            st.markdown(f"""
            <div class="metric-card" style="text-align:center;">
                <div style="font-size:2.5rem;">{CLASS_ICONS[cls]}</div>
                <div style="font-family:monospace;color:#4ade80;
                            font-size:0.85rem;margin:8px 0 4px;">{cls.upper()}</div>
                <div style="color:#6b7280;font-size:0.75rem;line-height:1.4;">
                    {CLASS_TIPS[cls]}
                </div>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown('<p class="section-title">How to Get Best Results</p>', unsafe_allow_html=True)

    tips_col1, tips_col2 = st.columns(2)
    with tips_col1:
        st.markdown("""
        <div class="metric-card">
            <div style="color:#4ade80;font-family:monospace;font-size:0.8rem;margin-bottom:8px;">
                ✓ GOOD IMAGES
            </div>
            <ul style="color:#9ca3af;font-size:0.85rem;line-height:1.8;padding-left:1.2rem;">
                <li>Single object, centered in frame</li>
                <li>Good lighting, no shadows</li>
                <li>Plain or simple background</li>
                <li>Clear, in-focus image</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)
    with tips_col2:
        st.markdown("""
        <div class="metric-card">
            <div style="color:#ef4444;font-family:monospace;font-size:0.8rem;margin-bottom:8px;">
                ✗ AVOID
            </div>
            <ul style="color:#9ca3af;font-size:0.85rem;line-height:1.8;padding-left:1.2rem;">
                <li>Multiple objects in one image</li>
                <li>Very dark or blurry photos</li>
                <li>Extremely small objects</li>
                <li>Heavily cropped images</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)

# ============================================================
# FOOTER
# ============================================================

st.markdown("---")
st.markdown("""
<div style="text-align:center;color:#6b7280;font-family:monospace;font-size:0.75rem;padding:1rem;">
    Smart Garbage Classification · Elsewedy University of Technology · Neural Networks & Deep Learning<br>
    Models: 3-TL Ensemble + Flip TTA (97.87%) · ConvNeXtTiny · MobileNetV2 · EfficientNetV2B0 · Custom CNN · Built with Streamlit
</div>
""", unsafe_allow_html=True)
