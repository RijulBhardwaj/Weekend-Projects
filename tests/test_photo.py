import numpy as np
import pytest

from weekend_apps import photo as ph


def test_encode_decode_roundtrip():
    img = ph.sample_dull_photo()
    for fmt in ("PNG", "JPG"):
        back = ph.load_image(ph.encode_image(img, fmt))
        assert back.shape == img.shape


def test_load_downscales():
    big = np.zeros((3000, 2000, 3), np.uint8)
    assert max(ph.load_image(ph.encode_image(big), max_side=800).shape[:2]) == 800


def test_auto_enhance_improves_contrast_and_keeps_shape():
    img = ph.sample_dull_photo()
    out = ph.auto_enhance(img)
    assert out.shape == img.shape and out.dtype == np.uint8
    assert out.std() > img.std()


def test_white_balance_reduces_cast():
    img = np.dstack([np.full((20, 20), v, np.uint8) for v in (200, 128, 60)])
    out = ph.white_balance(img).reshape(-1, 3).mean(0)
    assert out.max() - out.min() < 3


def test_order_points():
    pts = np.array([[10, 90], [90, 10], [10, 10], [90, 90]], np.float32)
    assert ph.order_points(pts).tolist() == [[10, 10], [90, 10], [90, 90], [10, 90]]


def test_document_scan_finds_page_and_makes_bw():
    doc = ph.sample_document_photo()
    quad = ph.find_document_contour(doc)
    assert quad is not None and quad.shape == (4, 2)
    scan, found, _ = ph.scan_document(doc)
    assert found and set(np.unique(scan)) <= {0, 255}
    assert scan.mean() > 180  # mostly white paper
    assert scan.shape[0] > scan.shape[1]  # portrait receipt, flattened


def test_document_scan_falls_back_without_page():
    flat = np.full((200, 300, 3), 120, np.uint8)
    scan, found, quad = ph.scan_document(flat)
    assert not found and quad is None and scan.shape == flat.shape


@pytest.mark.parametrize("name", list(ph.FILTERS))
def test_filters_and_intensity(name):
    img = ph.sample_dull_photo()
    full = ph.apply_filter(img, name, 1.0)
    assert full.shape == img.shape and full.dtype == np.uint8
    assert np.array_equal(ph.apply_filter(img, name, 0.0), img)
    assert not np.array_equal(full, img)


def test_remove_background_isolates_centred_subject():
    img = ph.sample_subject_photo()
    out, mask = ph.remove_background(img, (255, 255, 255))
    assert out.shape == img.shape and mask.shape == img.shape[:2]
    assert (mask[:15, :15] < 10).all()  # corner is background
    assert (mask[180:200, 230:250] > 245).all()  # subject centre kept
    assert (out[:10, :10] > 245).all()  # corner painted white
    red, _ = ph.remove_background(img, (255, 0, 0))
    assert red[2, 2].tolist() == [255, 0, 0]
