# Photo Studio

## Problem
Phone photos are often dull or colour-cast, receipts and notes photographed at an angle are hard to read, and people
want quick stylised looks. Photo Studio handles all three.

## What it does
1. **Auto-enhance**: gray-world white balance, CLAHE contrast on the lightness channel, non-local-means denoise, unsharp mask (each adjustable).
2. **Document scan**: finds the page outline (Canny edges, Otsu masks, largest convex quadrilateral), warps it flat with a perspective transform, then applies an adaptive threshold for a clean black-on-white scan. If no page is found it thresholds the whole image and says so.
3. **Artistic filters** with an intensity slider (blend with the original): pencil sketch, cartoon, watercolor, vintage, emboss, edge glow.

Before/after is shown side by side, with PNG and JPG download. Images are processed in memory only and downscaled to at most 1600 px on the long side.

## About the earlier RNN idea
This project originally planned a Bidirectional-LSTM image filter in TensorFlow/Keras. That model was never trained (no weights, no training data, no results), and TensorFlow does not install on Python 3.13, so the RNN code and the TensorFlow requirement were removed rather than shipped as a fake feature. Everything here is classical OpenCV image processing.

## Run
From the repository root: `pip install -r requirements.txt && streamlit run streamlit_app.py`, then open Photo Studio.
Code: `weekend_apps/photo.py` (logic, plus programmatically generated sample images, no downloads), `pages/photo_studio.py` (UI), `tests/test_photo.py`.
