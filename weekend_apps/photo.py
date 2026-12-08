"""Photo Studio: classical image processing (OpenCV). No neural networks, no external downloads.

All images are RGB uint8 numpy arrays (H, W, 3).
"""

from __future__ import annotations

import io

import cv2
import numpy as np
from PIL import Image

MAX_SIDE = 1600


# ----------------------------------------------------------------------- helpers
def load_image(data: bytes, max_side: int = MAX_SIDE) -> np.ndarray:
    """Decode bytes to RGB (EXIF-rotated) and downscale so the long side <= max_side."""
    from PIL import ImageOps

    img = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")
    arr = np.asarray(img)
    h, w = arr.shape[:2]
    s = max_side / max(h, w)
    if s < 1:
        arr = cv2.resize(arr, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    return arr


def encode_image(img: np.ndarray, fmt: str = "PNG", quality: int = 92) -> bytes:
    buf = io.BytesIO()
    pil = Image.fromarray(img)
    if fmt.upper() in ("JPG", "JPEG"):
        pil.save(buf, "JPEG", quality=quality)
    else:
        pil.save(buf, "PNG")
    return buf.getvalue()


def _blend(orig: np.ndarray, new: np.ndarray, amount: float) -> np.ndarray:
    amount = float(np.clip(amount, 0.0, 1.0))
    return cv2.addWeighted(orig, 1 - amount, new, amount, 0)


# ------------------------------------------------------------------ auto-enhance
def white_balance(img: np.ndarray) -> np.ndarray:
    """Gray-world white balance: scale channels so their means match."""
    f = img.astype(np.float32)
    means = f.reshape(-1, 3).mean(axis=0)
    gain = means.mean() / np.maximum(means, 1e-6)
    return np.clip(f * gain, 0, 255).astype(np.uint8)


def clahe_contrast(img: np.ndarray, clip: float = 2.0) -> np.ndarray:
    """CLAHE on the lightness channel only, so colours are preserved."""
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
    lab[:, :, 0] = cv2.createCLAHE(clipLimit=max(clip, 0.1), tileGridSize=(8, 8)).apply(lab[:, :, 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


def denoise(img: np.ndarray, strength: float = 5.0) -> np.ndarray:
    if strength <= 0:
        return img
    return cv2.fastNlMeansDenoisingColored(img, None, strength, strength, 7, 15)


def sharpen(img: np.ndarray, amount: float = 0.8) -> np.ndarray:
    """Unsharp mask."""
    if amount <= 0:
        return img
    blur = cv2.GaussianBlur(img, (0, 0), 2.0)
    return cv2.addWeighted(img, 1 + amount, blur, -amount, 0)


def auto_enhance(
    img: np.ndarray,
    wb: bool = True,
    clahe_clip: float = 2.0,
    denoise_strength: float = 4.0,
    sharpen_amount: float = 0.8,
) -> np.ndarray:
    out = img
    if wb:
        out = white_balance(out)
    if clahe_clip > 0:
        out = clahe_contrast(out, clahe_clip)
    out = denoise(out, denoise_strength)
    return sharpen(out, sharpen_amount)


# ---------------------------------------------------------------- document scan
def order_points(pts: np.ndarray) -> np.ndarray:
    """Order 4 points as top-left, top-right, bottom-right, bottom-left."""
    pts = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    s, d = pts.sum(axis=1), np.diff(pts, axis=1).ravel()
    return np.array(
        [pts[np.argmin(s)], pts[np.argmin(d)], pts[np.argmax(s)], pts[np.argmax(d)]], dtype=np.float32
    )


def find_document_contour(img: np.ndarray, min_area_frac: float = 0.15) -> np.ndarray | None:
    """Return the 4 corners (ordered, in original pixel coords) of the largest page-like quad, or None."""
    h, w = img.shape[:2]
    scale = 500.0 / max(h, w)
    small = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    gray = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_RGB2GRAY), (7, 7), 0)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))

    candidates = []
    edges = cv2.dilate(cv2.Canny(gray, 40, 120), kernel, iterations=2)
    candidates.append(edges)
    _, otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    candidates.append(cv2.morphologyEx(otsu, cv2.MORPH_CLOSE, kernel, iterations=3))
    candidates.append(cv2.morphologyEx(255 - otsu, cv2.MORPH_CLOSE, kernel, iterations=3))

    min_area = min_area_frac * small.shape[0] * small.shape[1]
    best, best_area = None, 0.0
    for mask in candidates:
        cnts, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        for c in sorted(cnts, key=cv2.contourArea, reverse=True)[:5]:
            area = cv2.contourArea(c)
            if area < min_area:
                break
            if area > 0.98 * small.shape[0] * small.shape[1]:
                continue  # the frame itself
            approx = cv2.approxPolyDP(c, 0.02 * cv2.arcLength(c, True), True)
            if len(approx) == 4 and cv2.isContourConvex(approx) and area > best_area:
                best, best_area = approx, area
    if best is None:
        return None
    return order_points(best.reshape(4, 2) / scale)


def warp_perspective(img: np.ndarray, quad: np.ndarray) -> np.ndarray:
    tl, tr, br, bl = quad
    width = int(max(np.linalg.norm(br - bl), np.linalg.norm(tr - tl)))
    height = int(max(np.linalg.norm(tr - br), np.linalg.norm(tl - bl)))
    dst = np.array([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]], dtype=np.float32)
    m = cv2.getPerspectiveTransform(quad.astype(np.float32), dst)
    return cv2.warpPerspective(img, m, (width, height), flags=cv2.INTER_CUBIC)


def binarize(img: np.ndarray, block: int = 31, c: int = 12) -> np.ndarray:
    """Adaptive threshold -> clean black-on-white scan (returned as RGB)."""
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    block = max(3, block | 1)
    bw = cv2.adaptiveThreshold(
        cv2.medianBlur(gray, 3), 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, block, c
    )
    return cv2.cvtColor(bw, cv2.COLOR_GRAY2RGB)


def scan_document(
    img: np.ndarray, block: int = 31, c: int = 12
) -> tuple[np.ndarray, bool, np.ndarray | None]:
    """Detect page -> perspective warp -> adaptive threshold.

    Returns (scan, found, quad). If no page contour is found, the whole image is thresholded
    (found=False, quad=None) so the user still gets a usable result.
    """
    quad = find_document_contour(img)
    if quad is None:
        return binarize(img, block, c), False, None
    return binarize(warp_perspective(img, quad), block, c), True, quad


def draw_quad(img: np.ndarray, quad: np.ndarray) -> np.ndarray:
    out = img.copy()
    cv2.polylines(
        out, [quad.astype(np.int32).reshape(-1, 1, 2)], True, (0, 200, 0), max(2, img.shape[1] // 200)
    )
    return out


# -------------------------------------------------------------- artistic filters
def sketch(img: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    blur = cv2.GaussianBlur(255 - gray, (21, 21), 0)
    return cv2.cvtColor(cv2.divide(gray, 255 - blur, scale=256.0), cv2.COLOR_GRAY2RGB)


def cartoon(img: np.ndarray) -> np.ndarray:
    gray = cv2.medianBlur(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY), 5)
    edges = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 9, 9)
    smooth = cv2.bilateralFilter(img, 9, 75, 75)
    # colour quantisation (deterministic)
    small = cv2.resize(smooth, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    data = small.reshape(-1, 3).astype(np.float32)
    cv2.setRNGSeed(0)
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 15, 1.0)
    _, _, centers = cv2.kmeans(data, 8, None, crit, 2, cv2.KMEANS_PP_CENTERS)
    centers = centers.astype(np.float32)
    flat = smooth.reshape(-1, 3).astype(np.float32)
    d = ((flat[:, None, :] - centers[None, :, :]) ** 2).sum(-1)
    quant = centers[d.argmin(1)].astype(np.uint8).reshape(img.shape)
    return cv2.bitwise_and(quant, cv2.cvtColor(edges, cv2.COLOR_GRAY2RGB))


def watercolor(img: np.ndarray) -> np.ndarray:
    out = cv2.medianBlur(cv2.bilateralFilter(img, 9, 75, 75), 7)
    hsv = cv2.cvtColor(out, cv2.COLOR_RGB2HSV).astype(np.float32)
    hsv[:, :, 1] = np.clip(hsv[:, :, 1] * 1.2, 0, 255)
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)


def vintage(img: np.ndarray) -> np.ndarray:
    k = np.array([[0.272, 0.534, 0.131], [0.349, 0.686, 0.168], [0.393, 0.769, 0.189]], dtype=np.float32)
    sepia = np.clip(cv2.transform(img.astype(np.float32), k), 0, 255)
    h, w = img.shape[:2]
    mask = cv2.getGaussianKernel(h, h / 2) * cv2.getGaussianKernel(w, w / 2).T
    mask = (mask / mask.max())[:, :, None]
    return np.clip(sepia * (0.35 + 0.65 * mask), 0, 255).astype(np.uint8)


def emboss(img: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32)
    k = np.array([[-2, -1, 0], [-1, 1, 1], [0, 1, 2]], dtype=np.float32)
    out = np.clip(cv2.filter2D(gray, -1, k) + 128, 0, 255).astype(np.uint8)
    return cv2.cvtColor(out, cv2.COLOR_GRAY2RGB)


def edge_glow(img: np.ndarray) -> np.ndarray:
    edges = cv2.Canny(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY), 100, 200)
    return cv2.addWeighted(img, 0.7, cv2.cvtColor(edges, cv2.COLOR_GRAY2RGB), 0.6, 0)


FILTERS = {
    "Pencil sketch": sketch,
    "Cartoon": cartoon,
    "Watercolor": watercolor,
    "Vintage": vintage,
    "Emboss": emboss,
    "Edge glow": edge_glow,
}


def apply_filter(img: np.ndarray, name: str, intensity: float = 1.0) -> np.ndarray:
    """Apply a named artistic filter, blended with the original by ``intensity`` (0..1)."""
    return _blend(img, FILTERS[name](img), intensity)


# ------------------------------------------------------------ background removal
def foreground_mask(
    img: np.ndarray, margin: float = 0.06, iters: int = 5, work_side: int = 480
) -> np.ndarray:
    """GrabCut foreground mask (uint8 0/255, same size as ``img``).

    Assumes the subject is roughly centred: everything within ``margin`` of the border starts as sure
    background and the rest as probable foreground. Works best on a subject against a plain backdrop.
    Runs on a downscaled copy for speed, then the mask is resized back.
    """
    h, w = img.shape[:2]
    s = min(1.0, work_side / max(h, w))
    small = cv2.resize(img, (max(8, int(w * s)), max(8, int(h * s))), interpolation=cv2.INTER_AREA)
    sh, sw = small.shape[:2]
    mx, my = max(1, int(sw * margin)), max(1, int(sh * margin))
    mask = np.full((sh, sw), cv2.GC_BGD, np.uint8)
    mask[my : sh - my, mx : sw - mx] = cv2.GC_PR_FGD
    bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
    cv2.setRNGSeed(0)
    cv2.grabCut(cv2.cvtColor(small, cv2.COLOR_RGB2BGR), mask, None, bgd, fgd, iters, cv2.GC_INIT_WITH_MASK)
    fg = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    return cv2.resize(fg, (w, h), interpolation=cv2.INTER_LINEAR)


def remove_background(
    img: np.ndarray, background=(255, 255, 255), feather: int = 3, **kw
) -> tuple[np.ndarray, np.ndarray]:
    """Replace the background with a flat colour. Returns (result RGB, mask 0..255)."""
    mask = foreground_mask(img, **kw)
    if feather > 0:
        mask = cv2.GaussianBlur(mask, (0, 0), feather)
    a = (mask.astype(np.float32) / 255.0)[:, :, None]
    bg = np.empty_like(img)
    bg[:] = np.array(background, np.uint8)
    out = img.astype(np.float32) * a + bg.astype(np.float32) * (1 - a)
    return out.astype(np.uint8), mask


def sample_subject_photo() -> np.ndarray:
    """Synthetic 'product shot': a red mug-like subject on a plain teal backdrop with light noise."""
    h, w = 360, 480
    img = np.full((h, w, 3), (40, 120, 130), np.uint8)
    cv2.ellipse(img, (240, 190), (95, 110), 0, 0, 360, (200, 40, 50), -1)
    cv2.ellipse(img, (350, 190), (35, 50), 0, -90, 90, (200, 40, 50), 18)
    cv2.circle(img, (210, 150), 20, (250, 220, 220), -1)
    img = img.astype(np.float32) + np.random.default_rng(2).normal(0, 4, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)


# ----------------------------------------------------- programmatic sample images
def sample_dull_photo(seed: int = 0) -> np.ndarray:
    """Synthetic low-contrast, colour-cast, noisy 'phone photo' (sky, hills, sun, house)."""
    h, w = 360, 540
    img = np.zeros((h, w, 3), np.uint8)
    for y in range(h):
        t = y / h
        img[y] = (np.array([90, 150, 235]) * (1 - t) + np.array([200, 225, 250]) * t).astype(np.uint8)
    cv2.circle(img, (440, 70), 35, (255, 235, 120), -1)
    cv2.fillPoly(
        img,
        [np.array([[0, 250], [150, 170], [320, 250], [450, 190], [540, 240], [540, 360], [0, 360]])],
        (40, 140, 60),
    )
    cv2.rectangle(img, (180, 230), (300, 310), (180, 70, 50), -1)
    cv2.fillPoly(img, [np.array([[170, 232], [240, 180], [310, 232]])], (110, 40, 30))
    cv2.rectangle(img, (225, 265), (255, 310), (240, 220, 160), -1)
    f = img.astype(np.float32)
    f = 110 + (f - 128) * 0.45  # flatten contrast
    f *= np.array([1.12, 1.0, 0.82], np.float32)  # warm colour cast
    f += np.random.default_rng(seed).normal(0, 6, f.shape)  # sensor noise
    return np.clip(f, 0, 255).astype(np.uint8)


def sample_document_photo() -> np.ndarray:
    """Synthetic phone photo of a receipt/note on a dark desk: rotated page, perspective, shading."""
    page = np.full((560, 400, 3), 238, np.uint8)
    cv2.putText(page, "CORNER CAFE", (60, 60), cv2.FONT_HERSHEY_DUPLEX, 1.0, (30, 30, 30), 2, cv2.LINE_AA)
    items = [
        ("Flat white", "3.80"),
        ("Croissant", "2.90"),
        ("Orange juice", "3.50"),
        ("Banana bread", "3.20"),
        ("Espresso", "2.60"),
    ]
    for i, (name, price) in enumerate(items):
        y = 130 + i * 50
        cv2.putText(page, name, (30, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (40, 40, 40), 1, cv2.LINE_AA)
        cv2.putText(page, price, (300, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (40, 40, 40), 1, cv2.LINE_AA)
    cv2.line(page, (30, 400), (370, 400), (60, 60, 60), 2)
    cv2.putText(page, "TOTAL  16.00", (30, 450), cv2.FONT_HERSHEY_DUPLEX, 0.9, (20, 20, 20), 2, cv2.LINE_AA)
    cv2.putText(page, "Thank you!", (110, 520), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (60, 60, 60), 1, cv2.LINE_AA)

    h, w = 640, 800
    desk = np.full((h, w, 3), (52, 40, 34), np.uint8)
    desk = (desk + np.random.default_rng(1).normal(0, 4, desk.shape)).clip(0, 255).astype(np.uint8)
    src = np.float32([[0, 0], [399, 0], [399, 559], [0, 559]])
    dst = np.float32([[210, 60], [590, 30], [640, 590], [160, 560]])
    m = cv2.getPerspectiveTransform(src, dst)
    warped = cv2.warpPerspective(page, m, (w, h))
    mask = cv2.warpPerspective(np.full(page.shape[:2], 255, np.uint8), m, (w, h))
    shade = np.tile(np.linspace(1.1, 0.7, w, dtype=np.float32), (h, 1))[:, :, None]  # uneven lighting
    warped = np.clip(warped.astype(np.float32) * shade, 0, 255).astype(np.uint8)
    out = np.where(mask[:, :, None] > 0, warped, desk)
    return out.astype(np.uint8)


SAMPLES = {
    "Dull landscape photo": sample_dull_photo,
    "Receipt on a desk": sample_document_photo,
    "Product on a plain backdrop": sample_subject_photo,
}
