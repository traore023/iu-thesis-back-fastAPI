"""Utilities for drawing annotations on medical images."""
from __future__ import annotations

import io
from typing import Optional

from PIL import Image, ImageDraw, ImageFont

from .schemas import BoundingBox


def draw_fused_box(
    image: Image.Image,
    bbox: BoundingBox,
    label: Optional[str] = None,
    confidence: Optional[float] = None,
    agreement: Optional[int] = None,
) -> bytes:
    """Draw a fused bounding box onto the provided image and return PNG bytes."""
    # Ensure we're in RGB for consistent drawing
    canvas = image.convert("RGB")
    draw = ImageDraw.Draw(canvas, "RGBA")

    x0, y0, x1, y1 = map(int, (bbox.xmin, bbox.ymin, bbox.xmax, bbox.ymax))
    outline = (34, 197, 94, 255)  # Green
    fill = (34, 197, 94, 60)

    # Draw semi-transparent overlay and outline
    draw.rectangle([x0, y0, x1, y1], outline=outline, width=4, fill=fill)

    parts = []
    if label:
        parts.append(label)
    if confidence is not None:
        parts.append(f"{confidence:.3f}")
    if agreement is not None:
        parts.append(f"{agreement}x")
    text = " • ".join(parts) if parts else "Tumor"

    font = ImageFont.load_default()
    bbox = draw.textbbox((0, 0), text, font=font)
    text_w = bbox[2] - bbox[0]
    text_h = bbox[3] - bbox[1]
    padding = 4
    text_x = max(x0, 0) + padding
    text_y = max(y0 - text_h - padding * 2, 0)
    background = [
        text_x - padding,
        text_y,
        text_x + text_w + padding,
        text_y + text_h + padding * 2,
    ]
    draw.rectangle(background, fill=outline)
    draw.text((text_x, text_y + padding), text, fill="white", font=font)

    buffer = io.BytesIO()
    canvas.save(buffer, format="PNG")
    return buffer.getvalue()
