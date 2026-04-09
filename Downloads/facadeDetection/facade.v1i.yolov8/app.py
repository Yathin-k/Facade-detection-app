import streamlit as st
import cv2
import tempfile
import numpy as np
from PIL import Image
from ultralytics import YOLO
import trimesh
from scipy.ndimage import gaussian_filter
import os
import base64

def get_base64_of_bin_file(bin_file):
    with open(bin_file, 'rb') as f:
        data = f.read()
    return base64.b64encode(data).decode()

# ==========================================
# 1. Page Config & CSS for Aesthetics
# ==========================================
st.set_page_config(
    page_title="Facade Defect Detection Pro",
    page_icon="🏢",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for Elegant, Sophisticated Design
st.markdown("""
<style>
    /* === ELEGANT BASE THEME === */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;800&family=Outfit:wght@300;700&display=swap');

    .stApp {
        background: #0F172A;
        color: #F8FAFC;
        font-family: 'Inter', sans-serif;
    }
    
    h1 {
        color: #F1F5F9 !important;
        font-family: 'Outfit', sans-serif;
        font-weight: 700 !important;
        font-size: 3.2rem !important;
        letter-spacing: -1.5px;
        margin-bottom: 0.5rem !important;
        text-shadow: 0 4px 20px rgba(0, 0, 0, 0.5);
    }
    
    h2, h3 {
        color: #CBD5E1 !important;
        font-family: 'Outfit', sans-serif;
        font-weight: 300 !important;
        letter-spacing: 0.5px;
    }
    
    [data-testid="stSidebar"] {
        background-color: #020617;
        border-right: 1px solid rgba(148, 163, 184, 0.1);
    }
    
    [data-testid="stSidebar"] h2 {
        font-weight: 700 !important;
        color: #F8FAFC !important;
        letter-spacing: -0.5px;
    }
    
    .metric-card {
        background: rgba(30, 41, 59, 0.4);
        backdrop-filter: blur(20px);
        border: 1px solid rgba(148, 163, 184, 0.1);
        border-radius: 20px;
        padding: 30px;
        box-shadow: 
            0 20px 25px -5px rgba(0, 0, 0, 0.1),
            0 10px 10px -5px rgba(0, 0, 0, 0.04);
        margin-bottom: 20px;
        transition: all 0.4s cubic-bezier(0.16, 1, 0.3, 1);
        position: relative;
    }
    
    .metric-card:hover {
        transform: translateY(-8px);
        background: rgba(30, 41, 59, 0.6);
        border-color: rgba(148, 163, 184, 0.3);
        box-shadow: 0 25px 50px -12px rgba(0, 0, 0, 0.5);
    }
    
    .metric-value {
        font-family: 'Outfit', sans-serif;
        font-size: 3rem;
        font-weight: 700;
        color: #F8FAFC;
        margin: 10px 0;
        letter-spacing: -2px;
    }
    
    .metric-label {
        color: #94A3B8;
        font-size: 0.75rem;
        text-transform: uppercase;
        letter-spacing: 3px;
        font-weight: 400;
    }
    
    .stButton > button {
        background: #F8FAFC;
        color: #0F172A;
        border: none;
        border-radius: 9999px;
        padding: 0.8rem 2.5rem;
        font-weight: 600;
        font-size: 0.9rem;
        transition: all 0.3s cubic-bezier(0.16, 1, 0.3, 1);
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1);
        text-transform: uppercase;
        letter-spacing: 1px;
    }
    
    .stButton > button:hover {
        transform: scale(1.05);
        background: #FFFFFF;
        box-shadow: 0 20px 25px -5px rgba(0, 0, 0, 0.2);
    }
    
    [data-testid="stFileUploader"] {
        background: rgba(15, 23, 42, 0.3);
        border: 2px dashed rgba(148, 163, 184, 0.2);
        border-radius: 20px;
        padding: 3rem;
        transition: border 0.3s ease;
    }
    
    [data-testid="stFileUploader"]:hover {
        border-color: rgba(148, 163, 184, 0.5);
    }
    
    .stSlider { padding: 1.5rem 0; }
    .stCheckbox label { font-size: 1rem; color: #E2E8F0; }
    
    ::-webkit-scrollbar { width: 6px; }
    ::-webkit-scrollbar-track { background: transparent; }
    ::-webkit-scrollbar-thumb { background: rgba(148, 163, 184, 0.2); border-radius: 10px; }
    ::-webkit-scrollbar-thumb:hover { background: rgba(148, 163, 184, 0.4); }
</style>
""", unsafe_allow_html=True)

# ==========================================
# 2. Model Loading (Facade only)
# ==========================================
@st.cache_resource
def load_model(version):
    model_path = "model_facade_v8_s.pt" if "v8" in version else "model_facade_v11_s.pt"
    if os.path.exists(model_path):
        try:
            return YOLO(model_path)
        except Exception as e:
            st.error(f"❌ Could not load Facade model ({version}): {e}")
            return None
    else:
        st.error(f"❌ Model file not found: {model_path} (Please train {version} first!)")
        return None

# ==========================================
# 3. Sidebar Controls
# ==========================================
with st.sidebar:
    st.markdown("""
    <div style="text-align: center; margin-bottom: 2.5rem; padding: 2rem 1rem; background: rgba(30, 41, 59, 0.4); border-radius: 24px; border: 1px solid rgba(148, 163, 184, 0.1);">
        <div style="font-size: 3.5rem; margin-bottom: 1rem; opacity: 0.9;">🏢</div>
        <h2 style="margin:0; font-family: 'Outfit', sans-serif; font-size: 2.2rem; font-weight: 700; color: #F8FAFC !important; letter-spacing: -1px;">FACADE</h2>
        <div style="height: 1px; background: linear-gradient(90deg, transparent, rgba(148, 163, 184, 0.3), transparent); margin: 1rem 0;"></div>
        <p style="color: #94A3B8; margin:0; font-size: 0.7rem; letter-spacing: 4px; text-transform: uppercase; font-weight: 400;">AI DEFECT INSPECTOR</p>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("---")
    st.subheader("⚙️ Analysis Settings")
    
    model_version = st.radio(
        "Model Version (Small - High Accuracy)", 
        ["YOLO v8s", "YOLO v11s"], 
        index=1, 
        help="Select the model architecture. These are the Small (s) versions trained for higher accuracy."
    )
    
    conf_threshold = st.slider(
        "Confidence Threshold",
        min_value=0.01, max_value=1.0, value=0.05, step=0.01,
        help="Lower this value if facade defects are not being detected."
    )
    
    # Load the model after the version is selected
    model = load_model(model_version)
    
    st.markdown("---")
    st.markdown("---")
    use_augmentation = st.checkbox("🚀 High Accuracy (TTA)", value=False, help="Enable Test-Time Augmentation. Slower but more accurate.")
    debug_mode = st.checkbox("🛠️ Debug Mode", value=False, help="Show raw model output for troubleshooting.")
    
    st.markdown("---")
    st.caption(f"v1.1 | Facade Model | Powered by {model_version}")

# ==========================================
# 4. Helper Functions
# ==========================================
def draw_detections(image, results, model_name):
    if not results:
        return image, 0, 0

    result = results[0]
    boxes = result.boxes

    count = 0
    hidden_count = 0
    color = (0, 255, 255)  # Cyan for Facade

    if boxes is not None:
        for box in boxes:
            conf = float(box.conf[0])
            if conf < conf_threshold:
                hidden_count += 1
                continue

            count += 1
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())

            cv2.rectangle(image, (x1, y1), (x2, y2), color, 3)

            text = f"{model_name} {conf:.2f}"
            (text_w, text_h), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
            cv2.rectangle(image, (x1, y1 - text_h - 10), (x1 + text_w + 10, y1), color, -1)
            cv2.putText(image, text, (x1 + 5, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)

    return image, count, hidden_count


def generate_heatmap(original_image, boxes_list):
    height, width = original_image.shape[:2]
    # Work at a lower resolution for the heatmap to ensure speed
    scale = 640.0 / max(height, width)
    low_h, low_w = int(height * scale), int(width * scale)
    
    accum_map = np.zeros((low_h, low_w), dtype=np.float32)
    if boxes_list:
        for box in boxes_list:
            x1, y1, x2, y2 = [int(v * scale) for v in box]
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
            radius = max((x2 - x1), (y2 - y1), 5)
            # Draw on the map directly
            cv2.circle(accum_map, (cx, cy), radius, 5.0, -1)
        
        # Single blur on the accumulated points
        accum_map = cv2.GaussianBlur(accum_map, (0, 0), sigmaX=5, sigmaY=5)
    
    # Resize map back to full size
    accum_map = cv2.resize(accum_map, (width, height))

    gray = cv2.cvtColor(original_image, cv2.COLOR_RGB2GRAY)
    inverted_gray = 255 - gray

    if np.max(accum_map) > 0:
        norm_accum = cv2.normalize(accum_map, None, 0, 1, cv2.NORM_MINMAX)
    else:
        norm_accum = np.zeros_like(accum_map)

    intensity_factor = 2.0
    modulated_map = inverted_gray.astype(np.float32) * norm_accum * intensity_factor

    if np.max(modulated_map) > 0:
        final_map = (modulated_map / np.max(modulated_map) * 255)
        gamma = 0.5
        final_map = np.power(final_map / 255.0, gamma) * 255
        final_map = final_map.astype(np.uint8)
    else:
        final_map = np.zeros((height, width), dtype=np.uint8)

    heatmap_color = cv2.applyColorMap(final_map, cv2.COLORMAP_JET)
    heatmap_rgb = cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2RGB)
    blended_img = cv2.addWeighted(original_image, 0.25, heatmap_rgb, 0.75, 0)

    return blended_img


def make_processed_image_3d(img_np):
    gray = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)
    heatmap_bgr = cv2.applyColorMap(gray, cv2.COLORMAP_JET)
    heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB)
    edges_binary = cv2.Canny(gray, 80, 160)
    combined = heatmap_rgb.astype(np.float32)
    edge_mask = (edges_binary / 255.0)[:, :, np.newaxis]
    edge_color = np.array([80, 0, 150], dtype=np.float32)
    combined = combined * (1 - edge_mask) + edge_color * edge_mask
    combined = np.clip(combined, 0, 255).astype(np.uint8)
    return combined, gray


def make_3d_glb(gray_img, color_img, output_path="output.glb", height_scale=12.0, smooth_sigma=1.2):
    gray = np.array(gray_img).astype(float)
    color = np.array(color_img).astype(np.uint8)
    h, w = gray.shape

    if smooth_sigma > 0:
        gray = gaussian_filter(gray, sigma=smooth_sigma)

    arr_min, arr_max = gray.min(), gray.max()
    norm = (gray - arr_min) / (arr_max - arr_min + 1e-9)
    height = norm * height_scale

    verts = np.zeros((h * w, 3), dtype=float)
    for y in range(h):
        for x in range(w):
            z = float(height[y, x])
            idx = y * w + x
            verts[idx] = [x, (h - 1 - y), z]

    faces = []
    for y in range(h - 1):
        for x in range(w - 1):
            i = y * w + x
            faces.append([i, i + 1, i + w])
            faces.append([i + 1, i + w + 1, i + w])
    faces = np.array(faces, dtype=np.int64)

    color_flat = color.reshape(-1, 3)
    alpha = np.full((color_flat.shape[0], 1), 255, dtype=np.uint8)
    colors = np.hstack([color_flat, alpha])

    mesh = trimesh.Trimesh(vertices=verts, faces=faces, vertex_colors=colors, process=False)
    mesh.export(output_path)
    return output_path


# ==========================================
# 5. Main Application Logic
# ==========================================
st.title("🏢 Facade Defect Detection")

col1, col2 = st.columns([0.7, 0.3])

with col1:
    st.markdown("### 1. Upload Image")
    uploaded_file = st.file_uploader("Upload Image (jpg, jpeg, png)", type=['jpg', 'jpeg', 'png'])

if uploaded_file is not None:
    file_type = uploaded_file.name.split('.')[-1].lower()

    if file_type in ['jpg', 'jpeg', 'png']:
        try:
            print(f"DEBUG: File uploaded: {uploaded_file.name} ({uploaded_file.size} bytes)")
            with st.spinner("🔍 Analyzing image... Please wait..."):
                image_pil = Image.open(uploaded_file).convert("RGB")
                print("DEBUG: Image opened and converted to RGB")
                image_np = np.array(image_pil)
                height, width = image_np.shape[:2]
                print(f"DEBUG: Image shape: {image_np.shape}")

                annotated_image = image_np.copy()
                all_boxes = []
                facade_count = 0
                hidden_count = 0

                if model is None:
                    st.error("⚠️ Facade model not loaded. Cannot perform detection.")
                else:
                    print(f"DEBUG: Starting inference with model {model_version} (TTA={use_augmentation})")
                    # Optimized inference: TTA is now optional for speed
                    res = model(image_pil, conf=0.01, iou=0.45, augment=use_augmentation, verbose=False)
                    print("DEBUG: Inference completed")

                    if debug_mode:
                        st.write("**Debug — Raw Results:**", res[0].boxes)

                    annotated_image, facade_count, hidden_count = draw_detections(annotated_image, res, model_version)

                    # Collect visible boxes for heatmap
                    if res and res[0].boxes is not None:
                        for b in res[0].boxes:
                            if float(b.conf[0]) >= conf_threshold:
                                all_boxes.append(list(map(int, b.xyxy[0].tolist())))
                    print(f"DEBUG: Collected {len(all_boxes)} boxes above threshold {conf_threshold}")

                print("DEBUG: Generating heatmap...")
                heatmap_image = generate_heatmap(image_np, all_boxes)
                print("DEBUG: Heatmap generated")

            # --- Rendering Phase ---
            with col1:
                st.markdown("### 2. Analysis Results")
                res_tab1, res_tab2, res_tab3 = st.tabs(["🖼️ Detections Overlay", "🔥 Thermal Heatmap", "📦 3D Model"])

                with res_tab1:
                    # Resize for display to avoid browser hang
                    display_annotated = cv2.resize(annotated_image, (1280, int(1280 * height / width))) if width > 1280 else annotated_image
                    st.image(display_annotated, caption=f"Detection View: {uploaded_file.name}", use_column_width=True)

                with res_tab2:
                    display_heatmap = cv2.resize(heatmap_image, (1280, int(1280 * height / width))) if width > 1280 else heatmap_image
                    st.image(display_heatmap, caption="Intensity Map (Red = High, Blue = Low)", use_column_width=True)

                with res_tab3:
                    try:
                        with st.spinner("📦 Generating 3D Model... (May take a few seconds)"):
                            color_texture, gray_height = make_processed_image_3d(image_np)
                            color_texture_res = cv2.resize(color_texture, (300, 300), interpolation=cv2.INTER_LANCZOS4)
                            gray_height_res = cv2.resize(gray_height, (300, 300), interpolation=cv2.INTER_LANCZOS4)

                            glb_filename = f"model_3d_{uploaded_file.name.split('.')[0]}.glb"
                            glb_path = os.path.join(tempfile.gettempdir(), glb_filename)
                            make_3d_glb(gray_height_res, color_texture_res, output_path=glb_path, height_scale=15.0)

                            if os.path.exists(glb_path):
                                st.success("✅ 3D Heightmap Ready!")
                                glb_base64 = get_base64_of_bin_file(glb_path)
                                model_viewer_html = f"""
                                <script type="module" src="https://ajax.googleapis.com/ajax/libs/model-viewer/3.3.0/model-viewer.min.js"></script>
                                <model-viewer src="data:model/gltf-binary;base64,{glb_base64}" alt="3D Defect Model" auto-rotate camera-controls shadow-intensity="1" 
                                    stage-light-intensity="2" environment-intensity="2" style="width: 100%; height: 500px; background-color: #1a1a2e; border-radius: 15px;">
                                </model-viewer>"""
                                st.components.v1.html(model_viewer_html, height=520)
                                with open(glb_path, "rb") as f:
                                    st.download_button("📥 Download 3D Model (.glb)", data=f, file_name=glb_filename, mime="model/gltf-binary")
                            else:
                                st.error("3D model file generation failed.")
                    except Exception as e:
                        st.error(f"Error generating 3D model: {e}")

            with col2:
                st.markdown("### 3. Report Summary")

                st.markdown(f"""<div class="metric-card" style="border-left: 5px solid #00BFFF;">
                    <div class="metric-label">{model_version} Defects</div>
                    <div class="metric-value">{facade_count}</div>
                </div>""", unsafe_allow_html=True)

                if hidden_count > 0:
                    st.warning(f"⚠️ {hidden_count} detections hidden due to low confidence. Try lowering the threshold!")
                if facade_count == 0 and hidden_count == 0:
                    st.info("No facade defects detected. Try lowering the threshold or check the image.")

        except Exception as e:
            st.error(f"🚨 An error occurred: {e}")
            st.info("Try refreshing the page or checking if the image file is valid.")

    else:
        st.warning(f"File type '{file_type}' is not supported. Please upload a JPG or PNG.")

else:
    with col1:
        st.info("👈 Please upload an image to start facade analysis.")
