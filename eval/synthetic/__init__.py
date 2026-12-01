"""Synthetic scanned PDFs with exact name labels, for the extraction benchmark.

The documents are written as vector PDFs, so the position of every word is
known exactly; then each page is rasterised and degraded like a scan, and only
the image is kept. Entry point: ``uv run python -m eval.synthetic.generate``.

Modules, in pipeline order: ``names`` (who appears) → ``content`` (what the
documents say) → ``layout`` (where each word goes, and the label boxes) →
``scan`` (image-only PDF with scanner-like noise) → ``generate`` (the CLI).
"""
