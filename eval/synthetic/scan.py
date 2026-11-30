"""Turns a vector PDF into an image-only PDF that looks scanned.

Each page is rasterised in grey levels, degraded at one of three levels, and
put back as a full-page image on a page of the same size, so the service
sees a scan (no text layer) whose boxes still match the labels.

Only photometric damage is applied (contrast, blur, noise, JPEG artefacts).
No rotation, skew or warping: those would move the words and make the
labelled boxes inexact.
"""

import io
from dataclasses import dataclass

import numpy as np
import pymupdf
from PIL import Image, ImageFilter

from eval.synthetic.layout import render_grayscale

WHITE = 255


@dataclass(frozen=True)
class Degradation:
    """How much scanner-like damage to apply.

    Attributes:
        darkest: grey level that black becomes (lower contrast when above 0).
        lightest: grey level that white becomes (grey paper when below 255).
        blur_radius_px: Gaussian blur radius, in pixels of the scan.
        noise_sigma: standard deviation of the Gaussian pixel noise.
        jpeg_quality: if set, the page is stored as a JPEG of this quality.
    """

    darkest: int
    lightest: int
    blur_radius_px: float
    noise_sigma: float
    jpeg_quality: int | None


DEGRADATIONS: dict[str, Degradation] = {
    "clean": Degradation(
        darkest=0, lightest=255, blur_radius_px=0.0, noise_sigma=0.0, jpeg_quality=None
    ),
    "mild": Degradation(
        darkest=20, lightest=240, blur_radius_px=0.5, noise_sigma=8.0, jpeg_quality=None
    ),
    "strong": Degradation(
        darkest=60, lightest=215, blur_radius_px=0.9, noise_sigma=18.0, jpeg_quality=30
    ),
}


def degrade(image: Image.Image, degradation: Degradation, rng: np.random.Generator) -> Image.Image:
    """Apply contrast loss, blur and noise to a grey-level page image.

    The order follows a scanner: the paper and ink tones, then the optics
    (blur), then the sensor (noise). JPEG compression is applied on saving.

    Args:
        image: a mode ``"L"`` image.
        degradation: the level to apply.
        rng: the noise generator; a fixed seed gives the same image.

    Returns:
        A new mode ``"L"`` image of the same size.
    """
    pixels = np.asarray(image, dtype=np.float32)
    tone_range = degradation.lightest - degradation.darkest
    pixels = degradation.darkest + pixels * (tone_range / WHITE)

    toned = Image.fromarray(pixels.round().astype(np.uint8), mode="L")
    if degradation.blur_radius_px > 0:
        toned = toned.filter(ImageFilter.GaussianBlur(degradation.blur_radius_px))

    pixels = np.asarray(toned, dtype=np.float32)
    if degradation.noise_sigma > 0:
        pixels = pixels + rng.normal(0.0, degradation.noise_sigma, size=pixels.shape)
    return Image.fromarray(np.clip(pixels, 0, WHITE).round().astype(np.uint8), mode="L")


def encode_image(image: Image.Image, jpeg_quality: int | None) -> bytes:
    """Encode a page image as PNG (lossless) or as JPEG of the given quality."""
    buffer = io.BytesIO()
    if jpeg_quality is None:
        image.save(buffer, format="PNG")
    else:
        image.save(buffer, format="JPEG", quality=jpeg_quality)
    return buffer.getvalue()


def scan_document(
    vector_pdf: pymupdf.Document, scan_dpi: int, degradation: Degradation, rng: np.random.Generator
) -> bytes:
    """Return an image-only PDF with one degraded scan per page of ``vector_pdf``.

    Args:
        vector_pdf: the drawn document.
        scan_dpi: resolution of the simulated scanner.
        degradation: the damage applied to every page.
        rng: the noise generator.

    Returns:
        The PDF bytes; every page keeps its size in points and has no text.
    """
    with pymupdf.open() as scanned:
        for vector_page in vector_pdf:
            gray_pixels = render_grayscale(vector_page, scan_dpi)
            page_image = degrade(Image.fromarray(gray_pixels, mode="L"), degradation, rng)
            page = scanned.new_page(width=vector_page.rect.width, height=vector_page.rect.height)
            page.insert_image(page.rect, stream=encode_image(page_image, degradation.jpeg_quality))
        return scanned.tobytes(garbage=3, deflate=True)
