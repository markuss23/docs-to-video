"""Turns documents into Markdown: MarkItDown reads the text, Claude describes the pictures."""

import base64
import hashlib
import logging
import re
from io import BytesIO
from pathlib import Path

import pdfplumber
from langchain_core.messages import HumanMessage
from langchain_core.runnables.config import ContextThreadPoolExecutor
from markitdown import FileConversionException, MarkItDown, StreamInfo
from PIL import Image, ImageOps

from videomaker.prompts import IMAGE_PROMPT, PAGE_PROMPT

API_TYPES = ("image/png", "image/jpeg", "image/gif", "image/webp")
MAX_BYTES = 7_000_000  # the API takes 10 MB after base64, which adds a third
MAX_SIDE = 8000  # px, the API refuses larger images
GOOD_SIDE = 2576  # px, Claude sees no more detail than this
MIN_PIXELS = 10_000  # smaller pictures are icons and not worth a paid call
MIN_PAGE_SHARE = 0.03  # of a PDF page covered by pictures; less is a logo

# The description is limited, so that a stray "![" cannot make the search slow.
PICTURE = re.compile(r"!\[((?:(?!!\[).){0,2000}?)\]\(data:[^,)]*;base64,([A-Za-z0-9+/=]+)[^)]*\)", re.DOTALL)

log = logging.getLogger(__name__)


def read(source: str, folder: Path, llm) -> str:
    """Return the document as Markdown, or an empty string when there is nothing to read."""
    kind = Path(source).suffix.lower()
    if kind in (".png", ".jpg", ".jpeg"):
        text = _describe(Path(source).read_bytes(), IMAGE_PROMPT, folder, llm)
        if text is None:
            raise ValueError(f"The model could not read the image {Path(source).name}")
        return text

    text, pictures = _convert(source, kind), []  # pictures: (name, data, prompt)
    if kind in (".docx", ".pptx"):
        text, pictures = _take_pictures(text)
    elif kind == ".pdf":
        pictures = _picture_pages(source)
    # This executor passes on the callbacks that record the costs.
    with ContextThreadPoolExecutor(4) as pool:
        found = list(pool.map(lambda picture: _describe(*picture[1:], folder, llm), pictures))
    if not re.sub(r"\[Picture \d+[^\]]*\]", "", text).strip() and not any(found):
        return ""
    parts = [
        f"## {name}\n\n{description or 'This picture could not be read.'}"
        for (name, *_), description in zip(pictures, found)
    ]
    return "\n\n".join([text, *parts])


def _convert(source: str, kind: str) -> str:
    converter, info = MarkItDown(enable_plugins=False), None
    if kind == ".txt":
        try:
            Path(source).read_bytes().decode()
            # MarkItDown guesses from the first 4 kB and fails when the first non-ASCII character comes later.
            info = StreamInfo(charset="utf-8")
        except UnicodeDecodeError:
            pass
    if kind in (".docx", ".pptx"):
        try:
            # Without the second option pictures in tables and headings are dropped.
            inline = ["td", "th", "h1", "h2", "h3", "h4", "h5", "h6"]
            return converter.convert_local(source, keep_data_uris=True, keep_inline_images_in=inline).text_content
        except FileConversionException:
            # A picture that is only linked, not stored in the file, breaks this way of reading.
            log.warning("Reading %s without its pictures", source, exc_info=True)
    return converter.convert_local(source, stream_info=info).text_content


def _take_pictures(text: str) -> tuple[str, list[tuple[str, bytes, str]]]:
    """Replace the pictures in the text with short marks, because a description would break a table."""
    numbers: dict[bytes, int] = {}

    def mark(match: re.Match) -> str:
        label, data = " ".join(re.sub(r"[\[\]]", " ", match[1]).split()), base64.b64decode(match[2])
        try:
            with Image.open(BytesIO(data)) as image:
                if image.width * image.height < MIN_PIXELS:
                    return label
        except Exception:
            pass  # reported as unreadable later
        # The same picture on more slides gets one number and one paid call.
        number = numbers.setdefault(data, len(numbers) + 1)
        return f"[Picture {number}{label and ': ' + label}]"

    text = PICTURE.sub(mark, text)
    return text, [(f"Picture {number}", data, IMAGE_PROMPT) for data, number in numbers.items()]


def _picture_pages(source: str) -> list[tuple[str, bytes, str]]:
    """Return the PDF pages with pictures as images. A scan can be cut into strips, so whole pages are safer."""
    pages = []
    with pdfplumber.open(source) as pdf:
        for page in pdf.pages:
            covered = sum(image["width"] * image["height"] for image in page.images)
            if covered >= MIN_PAGE_SHARE * page.width * page.height:
                out = BytesIO()
                resolution = min(150, 72 * GOOD_SIDE / max(page.width, page.height))
                page.to_image(resolution=resolution).original.convert("RGB").save(out, "PNG")
                prompt = PAGE_PROMPT if page.extract_text().strip() else IMAGE_PROMPT
                pages.append((f"Pictures on page {page.page_number}", out.getvalue(), prompt))
            page.close()
    return pages


def _describe(data: bytes, prompt: str, folder: Path, llm) -> str | None:
    """Return the picture as text, or None when it cannot be read. Paid replies are kept for the next attempt."""
    path = folder / f"image-{hashlib.sha256(prompt.encode() + data).hexdigest()[:16]}.txt"
    if path.exists():
        return path.read_text()
    try:
        url = _data_url(data)
    except Exception:
        log.warning("Unknown or damaged picture", exc_info=True)  # such as EMF drawings from Office
        return None
    content = [{"type": "text", "text": prompt}, {"type": "image_url", "image_url": {"url": url}}]
    reply = llm.invoke([HumanMessage(content)])
    stop = reply.response_metadata.get("stop_reason")
    if stop in ("refusal", "max_tokens") or not reply.text.strip():
        log.warning("No description of a picture (stop_reason: %s)", stop)
        return None
    path.write_text(reply.text)
    return reply.text


def _data_url(data: bytes) -> str:
    with Image.open(BytesIO(data)) as image:
        kind = Image.MIME.get(image.format)
        if kind not in API_TYPES or len(data) > MAX_BYTES or max(image.size) > MAX_SIDE:
            image = ImageOps.exif_transpose(image).convert("RGBA")
            image.thumbnail((GOOD_SIDE, GOOD_SIDE))
            flat, out = Image.new("RGB", image.size, "white"), BytesIO()
            flat.paste(image, mask=image)
            flat.save(out, "JPEG", quality=90)
            kind, data = "image/jpeg", out.getvalue()
    return f"data:{kind};base64,{base64.b64encode(data).decode()}"
