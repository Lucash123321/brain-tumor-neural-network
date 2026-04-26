import io

from PIL import Image


def make_jpeg_bytes(size: tuple = (32, 32), color=(120, 120, 120)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="JPEG")
    return buf.getvalue()


def make_png_bytes(size: tuple = (32, 32), color=(120, 120, 120)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="PNG")
    return buf.getvalue()


def make_oversized_jpeg_bytes(min_bytes: int) -> bytes:
    data = make_jpeg_bytes((512, 512))
    if len(data) >= min_bytes:
        return data
    return data + b"\x00" * (min_bytes - len(data) + 1)
