from pathlib import Path
from typing import Dict, List, Union

import numpy as np
from PIL import Image
from skimage.feature import graycomatrix, graycoprops

# Daftar 17 fitur citra yang diekstrak untuk Random Forest & EDA
FEATURE_NAMES: List[str] = [
    "r_mean",
    "g_mean",
    "b_mean",
    "r_std",
    "g_std",
    "b_std",
    "h_mean",
    "s_mean",
    "v_mean",
    "h_std",
    "s_std",
    "v_std",
    "glcm_contrast",
    "glcm_dissimilarity",
    "glcm_homogeneity",
    "glcm_energy",
    "glcm_correlation",
]


def extract_features_from_pil(
    image: Image.Image, image_size: tuple = (224, 224)
) -> Dict[str, float]:
    """
    Mengekstrak 17 fitur numerik (6 RGB, 6 HSV, 5 tekstur GLCM) dari objek PIL Image.
    Tahapan preprocessing internal:
    1. Konversi ke RGB
    2. Resize seragam (default 224x224)
    3. Konversi ke ruang warna HSV dan Grayscale
    4. Normalisasi nilai warna ke rentang [0, 1]
    """
    # Pastikan format RGB dan ukuran seragam
    img_rgb = image.convert("RGB").resize(image_size)

    # Normalisasi RGB ke [0, 1]
    rgb_arr = np.asarray(img_rgb, dtype=np.float32) / 255.0

    # Konversi ke HSV dan normalisasi ke [0, 1]
    img_hsv = img_rgb.convert("HSV")
    hsv_arr = np.asarray(img_hsv, dtype=np.float32) / 255.0

    # Konversi ke Grayscale dan kuantisasi ke 32 level untuk perhitungan GLCM yang cepat
    img_gray = img_rgb.convert("L")
    gray_arr = np.asarray(img_gray, dtype=np.uint8)
    gray_quantized = (gray_arr // 8).astype(np.uint8)

    # Hitung matriks GLCM pada 4 sudut (0, 45, 90, 135 derajat) lalu ambil rata-ratanya
    angles = [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4]
    glcm = graycomatrix(
        gray_quantized,
        distances=[1],
        angles=angles,
        levels=32,
        symmetric=True,
        normed=True,
    )

    features: Dict[str, float] = {
        # Fitur warna RGB (Mean & Std)
        "r_mean": float(np.mean(rgb_arr[:, :, 0])),
        "g_mean": float(np.mean(rgb_arr[:, :, 1])),
        "b_mean": float(np.mean(rgb_arr[:, :, 2])),
        "r_std": float(np.std(rgb_arr[:, :, 0])),
        "g_std": float(np.std(rgb_arr[:, :, 1])),
        "b_std": float(np.std(rgb_arr[:, :, 2])),
        # Fitur warna HSV (Mean & Std)
        "h_mean": float(np.mean(hsv_arr[:, :, 0])),
        "s_mean": float(np.mean(hsv_arr[:, :, 1])),
        "v_mean": float(np.mean(hsv_arr[:, :, 2])),
        "h_std": float(np.std(hsv_arr[:, :, 0])),
        "s_std": float(np.std(hsv_arr[:, :, 1])),
        "v_std": float(np.std(hsv_arr[:, :, 2])),
        # Fitur tekstur GLCM
        "glcm_contrast": float(np.mean(graycoprops(glcm, "contrast"))),
        "glcm_dissimilarity": float(np.mean(graycoprops(glcm, "dissimilarity"))),
        "glcm_homogeneity": float(np.mean(graycoprops(glcm, "homogeneity"))),
        "glcm_energy": float(np.mean(graycoprops(glcm, "energy"))),
        "glcm_correlation": float(np.mean(graycoprops(glcm, "correlation"))),
    }

    return features


def extract_features_from_path(
    image_path: Union[str, Path], image_size: tuple = (224, 224)
) -> Dict[str, float]:
    """Membuka file gambar dari path dan mengekstrak 17 fitur numerik."""
    with Image.open(image_path) as img:
        return extract_features_from_pil(img, image_size=image_size)


def features_dict_to_array(features: Dict[str, float]) -> np.ndarray:
    """Mengubah dictionary fitur menjadi array 2D (1, 17) sesuai urutan FEATURE_NAMES."""
    values = [features[name] for name in FEATURE_NAMES]
    return np.array([values], dtype=np.float32)
