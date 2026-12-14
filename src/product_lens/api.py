import base64
import binascii
import io
from functools import lru_cache

from fastapi import FastAPI, HTTPException
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, Field

from .core import Search

app = FastAPI(title="Product Lens", version="0.1.0")
Image.MAX_IMAGE_PIXELS = 16_000_000


class Query(BaseModel):
    image_base64: str = Field(min_length=4, max_length=4_000_000)
    k: int = Field(default=10, ge=1, le=10)


def decode_image(encoded):
    try:
        raw = base64.b64decode(encoded, validate=True)
        image = Image.open(io.BytesIO(raw))
        if image.width * image.height > 16_000_000:
            raise ValueError("Image exceeds 16 megapixels")
        image.load()
        return image
    except (
        binascii.Error,
        ValueError,
        UnidentifiedImageError,
        OSError,
        Image.DecompressionBombError,
    ) as error:
        raise HTTPException(422, "Provide a valid base64 image, at most 16 megapixels") from error


@lru_cache
def get_search():
    return Search()


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/search")
def search(query: Query):
    image = decode_image(query.image_base64)
    try:
        return {"results": get_search().search(image, query.k)}
    except FileNotFoundError as error:
        raise HTTPException(503, "Download artifacts or run training first") from error
