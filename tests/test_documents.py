import io
import zipfile

import pytest
from langchain_core.messages import AIMessage
from PIL import Image, ImageDraw
from pptx import Presentation

from videomaker import documents
from videomaker.prompts import IMAGE_PROMPT, PAGE_PROMPT


class FakeLLM:
    """Records (prompt, data URL) of every call."""

    def __init__(self, stop_reason="end_turn"):
        self.calls, self.stop_reason = [], stop_reason

    def invoke(self, messages):
        prompt, image = messages[0].content
        self.calls.append((prompt["text"], image["image_url"]["url"]))
        return AIMessage("83 % growth", response_metadata={"stop_reason": self.stop_reason})


def picture(color="red", size=(300, 200), kind="PNG"):
    out = io.BytesIO()
    Image.new("RGB", size, color).save(out, kind)
    return out.getvalue()


def deck(path, *pictures):
    presentation = Presentation()
    for data in pictures:
        slide = presentation.slides.add_slide(presentation.slide_layouts[5])
        slide.shapes.title.text = "Results"
        slide.shapes.add_picture(io.BytesIO(data), 0, 0)
    presentation.save(path)
    return str(path)


def word(path, data):
    """The smallest Word file with one picture, placed in a table."""
    names = ('xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main" '
             'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
             'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
             'xmlns:wp="http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing" '
             'xmlns:pic="http://schemas.openxmlformats.org/drawingml/2006/picture"')
    drawing = ('<w:drawing><wp:inline><wp:docPr id="1" name="p" descr="Sales&#10;[chart]"/><a:graphic><a:graphicData>'
               '<pic:pic><pic:blipFill><a:blip r:embed="rId1"/></pic:blipFill></pic:pic>'
               '</a:graphicData></a:graphic></wp:inline></w:drawing>')
    cells = "".join(f"<w:tc><w:p><w:r>{c}</w:r></w:p></w:tc>" for c in ("<w:t>Before</w:t>", drawing, "<w:t>After</w:t>"))
    package = "http://schemas.openxmlformats.org/package/2006"
    office = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
    with zipfile.ZipFile(path, "w") as file:
        file.writestr("[Content_Types].xml", f'<Types xmlns="{package}/content-types">'
                      '<Default Extension="png" ContentType="image/png"/><Default Extension="xml" ContentType="application/xml"/>'
                      '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
                      '<Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.'
                      'wordprocessingml.document.main+xml"/></Types>')
        file.writestr("_rels/.rels", f'<Relationships xmlns="{package}/relationships"><Relationship Id="r" '
                      f'Type="{office}/officeDocument" Target="word/document.xml"/></Relationships>')
        file.writestr("word/_rels/document.xml.rels", f'<Relationships xmlns="{package}/relationships"><Relationship '
                      f'Id="rId1" Type="{office}/image" Target="media/p.png"/></Relationships>')
        file.writestr("word/document.xml", f"<w:document {names}><w:body><w:tbl><w:tr>{cells}</w:tr></w:tbl></w:body></w:document>")
        file.writestr("word/media/p.png", data)
    return str(path)


def test_powerpoint_pictures(tmp_path):
    llm = FakeLLM()
    source = deck(tmp_path / "deck.pptx", picture("red"), picture("red"), picture("blue"), picture(size=(40, 40)))
    text = documents.read(source, tmp_path, llm)
    assert len(llm.calls) == 2  # a repeated picture is paid once, an icon never
    assert text.count("[Picture 1") == 2 and text.count("[Picture 2") == 1
    assert "## Picture 2\n\n83 % growth" in text and "Results" in text and "base64" not in text
    # A retry after a failure finds the paid descriptions.
    assert documents.read(source, tmp_path, llm) == text and len(llm.calls) == 2


def test_word_picture_in_a_table(tmp_path):
    llm = FakeLLM()
    text = documents.read(word(tmp_path / "report.docx", picture()), tmp_path, llm)
    assert [prompt for prompt, _ in llm.calls] == [IMAGE_PROMPT]
    assert "| Before | [Picture 1: Sales chart] | After |" in text
    assert text.endswith("## Picture 1\n\n83 % growth")


def test_scanned_pdf(tmp_path):
    llm = FakeLLM()
    scan = Image.new("RGB", (800, 1100), "white")
    ImageDraw.Draw(scan).text((100, 100), "Invoice", fill="black")
    scan.save(tmp_path / "scan.pdf", save_all=True, append_images=[scan.rotate(180)])
    text = documents.read(str(tmp_path / "scan.pdf"), tmp_path, llm)
    assert [prompt for prompt, _ in llm.calls] == [IMAGE_PROMPT] * 2
    assert text.index("## Pictures on page 1") < text.index("## Pictures on page 2")


@pytest.mark.parametrize(("side", "prompts"), [(300, [PAGE_PROMPT]), (60, [])])
def test_pdf_page_with_text(tmp_path, side, prompts):
    """A picture on a page of text is read, a logo is not."""
    pixels = b"\xff\x00\x00"
    content = b"BT /F 24 Tf 50 700 Td (Yearly report) Tj ET q %d 0 0 %d 100 100 cm /I Do Q" % (side, side)
    objects = [
        b"<</Type/Catalog/Pages 2 0 R>>",
        b"<</Type/Pages/Kids[3 0 R]/Count 1>>",
        b"<</Type/Page/Parent 2 0 R/MediaBox[0 0 595 842]/Contents 4 0 R/Resources<</Font<</F 5 0 R>>/XObject<</I 6 0 R>>>>>>",
        b"<</Length %d>>stream\n%s\nendstream" % (len(content), content),
        b"<</Type/Font/Subtype/Type1/BaseFont/Helvetica>>",
        b"<</Type/XObject/Subtype/Image/Width 1/Height 1/ColorSpace/DeviceRGB/BitsPerComponent 8/Length 3>>stream\n"
        + pixels + b"\nendstream",
    ]
    data, offsets = b"%PDF-1.4\n", []
    for number, body in enumerate(objects, 1):
        offsets.append(len(data))
        data += b"%d 0 obj\n%s\nendobj\n" % (number, body)
    table = b"".join(b"%010d 00000 n \n" % offset for offset in offsets)
    data += b"xref\n0 7\n0000000000 65535 f \n%strailer<</Size 7/Root 1 0 R>>\nstartxref\n%d\n%%%%EOF" % (table, len(data))
    (tmp_path / "report.pdf").write_bytes(data)
    llm = FakeLLM()
    text = documents.read(str(tmp_path / "report.pdf"), tmp_path, llm)
    assert "Yearly report" in text
    assert [prompt for prompt, _ in llm.calls] == prompts


def test_refused_picture_does_not_stop_a_document(tmp_path):
    llm = FakeLLM(stop_reason="refusal")
    assert "This picture could not be read." in documents.read(deck(tmp_path / "a.pptx", picture()), tmp_path, llm)
    assert not list(tmp_path.glob("image-*"))
    Image.new("RGB", (800, 1100), "white").save(tmp_path / "scan.pdf")
    assert documents.read(str(tmp_path / "scan.pdf"), tmp_path, llm) == ""  # reported as a source without text


def test_picture_the_api_would_refuse_is_converted(tmp_path, monkeypatch):
    llm = FakeLLM()
    documents.read(deck(tmp_path / "a.pptx", picture(kind="TIFF")), tmp_path, llm)
    monkeypatch.setattr(documents, "MAX_BYTES", 100)
    (tmp_path / "photo.png").write_bytes(picture(size=(3000, 1500)))
    documents.read(str(tmp_path / "photo.png"), tmp_path, llm)
    assert [url[:22] for _, url in llm.calls] == ["data:image/jpeg;base64"] * 2
