"""PDF and scans to Markdown with Docling (MIT), tables kept."""

import tempfile
import urllib.request

from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions, RapidOcrOptions
from docling.document_converter import DocumentConverter, PdfFormatOption

MAX_BYTES = 50 * 1024 * 1024
MAX_PAGES = 200

OPTIONS = PdfPipelineOptions()
OPTIONS.do_ocr = True
# Named, so that the engine does not change with what happens to be installed.
OPTIONS.ocr_options = RapidOcrOptions()
CONVERTER = DocumentConverter(format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=OPTIONS)})
CONVERTER.initialize_pipeline(InputFormat.PDF)


def handler(url: str) -> dict:
    if not url.startswith(("https://", "http://")):
        raise ValueError("url must start with http:// or https://")
    request = urllib.request.Request(url, headers={"User-Agent": "zylora-pdf"})
    with tempfile.NamedTemporaryFile(suffix=".pdf") as file:
        with urllib.request.urlopen(request, timeout=60) as response:
            data = response.read(MAX_BYTES + 1)
        if len(data) > MAX_BYTES:
            raise ValueError("the file is larger than 50 MB")
        if not data.startswith(b"%PDF"):
            raise ValueError("the link is not a PDF")
        file.write(data)
        file.flush()
        result = CONVERTER.convert(file.name, max_num_pages=MAX_PAGES)
    return {"markdown": result.document.export_to_markdown(), "pages": len(result.document.pages)}
