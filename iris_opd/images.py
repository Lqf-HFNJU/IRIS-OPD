"""Image orientation with explicit EXIF and XMP handling."""

from __future__ import annotations
import re
from PIL import Image, ImageOps

ORIENTATION_TAG = 274
TRANSPOSITIONS = {
    2: Image.Transpose.FLIP_LEFT_RIGHT,
    3: Image.Transpose.ROTATE_180,
    4: Image.Transpose.FLIP_TOP_BOTTOM,
    5: Image.Transpose.TRANSPOSE,
    6: Image.Transpose.ROTATE_270,
    7: Image.Transpose.TRANSVERSE,
    8: Image.Transpose.ROTATE_90,
}
_XMP_ORIENTATION = re.compile(b'tiff:Orientation(?:="|>)([0-9])')


def declared_orientation(image: Image.Image) -> int | None:
    try:
        value = image.getexif().get(ORIENTATION_TAG)
    except Exception:
        value = None
    if value is None:
        packet = image.info.get("xmp") or image.info.get("XML:com.adobe.xmp")
        if isinstance(packet, str):
            packet = packet.encode("utf-8", "replace")
        if packet:
            match = _XMP_ORIENTATION.search(packet)
            if match:
                value = int(match[1])
    try:
        value = int(value)
    except (TypeError, ValueError):
        return None
    return value if value in range(1, 9) else None


def oriented(image: Image.Image) -> Image.Image:
    orientation = declared_orientation(image)
    if orientation is None or orientation == 1:
        return ImageOps.exif_transpose(image)
    if image.getexif().get(ORIENTATION_TAG) is not None:
        return ImageOps.exif_transpose(image)
    transposed = image.transpose(TRANSPOSITIONS[orientation])
    exif = transposed.getexif()
    exif.pop(ORIENTATION_TAG, None)
    transposed.info.pop("xmp", None)
    transposed.info.pop("XML:com.adobe.xmp", None)
    if "exif" in transposed.info:
        transposed.info["exif"] = exif.tobytes()
    return transposed
