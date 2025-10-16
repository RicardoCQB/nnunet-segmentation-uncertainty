# app.py

import io
import streamlit as st
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import visualization_utils as vu  # Import our new backend module

# --- Streamlit App ---
st.set_page_config(layout="wide", page_title="Segmentation Viewer")

# --- Constants and Paths ---
EXP_PATH = 'relevant_experiment_savings'
EXCEL_PATH = (
    r'uncertainty_distribution_distgt15'
    r'\uncertainty_threshold_analysis'
    r'\optimal_uncertainty_thresholds.xlsx'
)

# --- Load Data ---
exps, images_per_exp = vu.scan_experiments(EXP_PATH)

# --- Sidebar Controls ---
st.sidebar.title("Display Controls")
sel_exp = st.sidebar.selectbox("Experiment", exps)
sel_img = st.sidebar.selectbox("Image ID", images_per_exp[sel_exp])
view_plane = st.sidebar.radio("View plane", ["Axial", "Coronal", "Sagittal"])
vol_shape = vu.get_volume_shape(EXP_PATH, sel_exp, sel_img)
axis = {"Axial": 2, "Coronal": 1, "Sagittal": 0}[view_plane]
slice_idx = st.sidebar.slider("Slice index", 0, vol_shape[axis] - 1, vol_shape[axis] // 2)
crop_mm = st.sidebar.slider("Crop size (mm)", 50, 500, 200, 10)

st.sidebar.markdown("---")
st.sidebar.subheader("Layer Visibility")
show_gt = st.sidebar.checkbox("Ground truth", True)
show_seg = st.sidebar.checkbox("Segmentation", True)
show_unc = st.sidebar.checkbox("Uncertainty map", True)

st.sidebar.markdown("---")
st.sidebar.subheader("Uncertainty Settings")
viz_mode = st.sidebar.selectbox("Uncertainty mode", ["Classic", "No Borders"])
if viz_mode == "No Borders":
    border_dist_mm = st.sidebar.slider("Border effect distance (mm)", 0.0, 10.0, 3.0, 0.1)
else:
    border_dist_mm = None

best_exp_treshold = vu.extract_treshold_from_exp(EXCEL_PATH, sel_exp)
st.sidebar.markdown(f"**Optimal Threshold: {best_exp_treshold:.3f}**")
best_unc_thr = st.sidebar.slider("Rescaling uncertainty threshold", 0.0, 1.0, float(best_exp_treshold), 0.001)
disp_unc_thr = st.sidebar.slider("Display uncertainty threshold", 0.0, 1.0, 0.0, 0.001)
unc_opacity = st.sidebar.slider("Uncertainty opacity", 0.0, 1.0, 1.0, 0.01)

# --- Main Display ---
col1, col2, col3 = st.columns([1, 3, 1])  # Adjust column ratios for a better layout

with col2:
    st.header(f"Viewer: {sel_exp} / {sel_img}")

    layers = st.cache_data(vu.prepare_layers)(
        EXP_PATH, sel_exp, sel_img, crop_mm, best_unc_thr,
        viz_mode, border_dist_mm, view_plane, slice_idx
    )

    fig, ax = plt.subplots(figsize=(12, 12))
    ax.imshow(layers["orig"], cmap='gray', origin='lower', extent=layers["extent"])

    if show_gt:
        ax.imshow(np.ma.masked_where(layers["gt"] == 0, layers["gt"]), cmap='Reds', alpha=0.5, origin='lower',
                  extent=layers["extent"])
    if show_seg:
        ax.imshow(np.ma.masked_where(layers["seg"] == 0, layers["seg"]), cmap='Blues', alpha=0.5, origin='lower',
                  extent=layers["extent"])
    if show_unc:
        im = ax.imshow(np.ma.masked_where(layers["unc"] < disp_unc_thr, layers["unc"]), cmap='viridis', vmin=0, vmax=1,
                       alpha=unc_opacity, origin='lower', extent=layers["extent"])
        cbar = fig.colorbar(im, orientation='horizontal', pad=0.04, shrink=0.8)
        cbar.set_label("Rescaled Uncertainty")

    handles = []
    if show_gt: handles.append(mpatches.Patch(color='red', label='Ground Truth'))
    if show_seg: handles.append(mpatches.Patch(color='blue', label='Segmentation'))
    if handles: ax.legend(handles=handles, loc='upper right')

    ax.set_title(f"{view_plane} View | Slice: {slice_idx}")
    ax.set_xlabel("mm")
    ax.set_ylabel("mm")
    ax.axis('on')
    fig.tight_layout()
    st.pyplot(fig)

    # Download button
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches='tight')
    st.download_button(
        "Save Image", buf,
        file_name=f"{sel_exp}_{sel_img}_{view_plane}_slice{slice_idx}.png",
        mime="image/png"
    )