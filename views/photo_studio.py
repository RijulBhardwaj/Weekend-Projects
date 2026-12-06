"""Photo Studio page (thin UI over weekend_apps.photo)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import streamlit as st  # noqa: E402

from weekend_apps import photo as ph  # noqa: E402

st.title("Photo Studio")
st.caption(
    "Fix dull phone photos, turn a snapshot of a receipt into a clean scan, or add an artistic look. "
    "Classical OpenCV processing, runs entirely on the server, nothing is stored."
)


def get_image():
    up = st.file_uploader("Upload a photo", type=["png", "jpg", "jpeg", "webp"])
    sample = st.selectbox("...or use a generated sample", list(ph.SAMPLES))
    if up is not None:
        return ph.load_image(up.getvalue()), "photo"
    return ph.SAMPLES[sample](), sample


def show(before, after, name, label):
    c1, c2 = st.columns(2)
    c1.image(before, caption="Before", width="stretch")
    c2.image(after, caption="After", width="stretch")
    d1, d2, _ = st.columns([1, 1, 3])
    base = name.replace(" ", "_").lower()
    d1.download_button(
        "Download PNG", ph.encode_image(after, "PNG"), f"{base}_{label}.png", "image/png", type="primary"
    )
    d2.download_button("Download JPG", ph.encode_image(after, "JPG"), f"{base}_{label}.jpg", "image/jpeg")


img, name = get_image()
tab_enh, tab_scan, tab_art, tab_bg = st.tabs(
    ["Auto-enhance", "Document scan", "Artistic filters", "Remove background"]
)

with tab_enh:
    c = st.columns(4)
    wb = c[0].checkbox("White balance", True)
    clip = c[1].slider("Contrast (CLAHE)", 0.0, 6.0, 2.0, 0.5)
    dn = c[2].slider("Denoise", 0.0, 15.0, 4.0, 1.0)
    sh = c[3].slider("Sharpen", 0.0, 2.0, 0.8, 0.1)
    with st.spinner("Enhancing..."):
        out = ph.auto_enhance(img, wb, clip, dn, sh)
    show(img, out, name, "enhanced")

with tab_scan:
    st.write("Finds the page outline, flattens the perspective, then applies an adaptive threshold.")
    c = st.columns(2)
    block = c[0].slider("Threshold window (px)", 11, 91, 31, 2)
    cc = c[1].slider("Threshold offset", 2, 30, 12, 1)
    scan, found, quad = ph.scan_document(img, block, cc)
    if found:
        st.success("Page outline detected and straightened.")
    else:
        st.warning(
            "No page outline found, so the whole image was thresholded instead. "
            "Try a photo where the page sits on a contrasting surface."
        )
    show(ph.draw_quad(img, quad) if found else img, scan, name, "scan")

with tab_art:
    f = st.selectbox("Filter", list(ph.FILTERS))
    amount = st.slider("Intensity", 0.0, 1.0, 1.0, 0.05)
    with st.spinner("Applying..."):
        out = ph.apply_filter(img, f, amount)
    show(img, out, name, f.lower().replace(" ", "_"))

with tab_bg:
    st.write(
        "Cuts out a centred subject (GrabCut, classical OpenCV, no download) and puts it on a flat colour. "
        "Works best on a product or object against a plain backdrop; busy scenes will need a neural model."
    )
    c = st.columns(2)
    colour = c[0].color_picker("New background", "#FFFFFF")
    margin = c[1].slider("Border treated as background (%)", 2, 20, 6, 1) / 100
    rgb = tuple(int(colour[i : i + 2], 16) for i in (1, 3, 5))
    with st.spinner("Cutting out the subject..."):
        out, _ = ph.remove_background(img, rgb, margin=margin)
    show(img, out, name, "no_background")
