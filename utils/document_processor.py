
import pymupdf
from docx import Document
from pptx import Presentation


# --------------------------------
# PDF EXTRACTION
# --------------------------------

def extract_pdf(file):

    extracted_pages = []

    pdf = pymupdf.open(
        stream=file.getvalue(),
        filetype="pdf"
    )

    for page_number, page in enumerate(pdf, start=1):

        text = page.get_text("text").strip()

        if text:

            extracted_pages.append({
                "text": text,
                "metadata": {
                    "source": file.name,
                    "page": page_number,
                    "file_type": "PDF",
                    "location_type": "page"
                }
            })

    pdf.close()

    return extracted_pages


# --------------------------------
# WORD EXTRACTION
# --------------------------------

def extract_word(file):

    extracted_pages = []

    document = Document(file)

    for paragraph_number, paragraph in enumerate(
        document.paragraphs, start=1
    ):

        text = paragraph.text.strip()

        if text:

            extracted_pages.append({
                "text": text,
                "metadata": {
                    "source": file.name,
                    "page": paragraph_number,
                    "file_type": "Word",
                    "location_type": "paragraph"
                }
            })

    # Extract Word tables
    for table_number, table in enumerate(
        document.tables, start=1
    ):

        for row_number, row in enumerate(
            table.rows, start=1
        ):

            text = " | ".join(
                cell.text.strip() for cell in row.cells
            )

            if text.strip():

                extracted_pages.append({
                    "text": text,
                    "metadata": {
                        "source": file.name,
                        "page": row_number,
                        "file_type": "Word",
                        "location_type": f"table_{table_number}_row"
                    }
                })

    return extracted_pages


# --------------------------------
# POWERPOINT EXTRACTION
# --------------------------------

def extract_powerpoint(file):

    extracted_pages = []

    presentation = Presentation(file)

    for slide_number, slide in enumerate(
        presentation.slides, start=1
    ):

        slide_text = []

        for shape in slide.shapes:

            if shape.has_text_frame:

                text = shape.text.strip()

                if text:
                    slide_text.append(text)

            if shape.has_table:

                for row in shape.table.rows:

                    row_text = " | ".join(
                        cell.text.strip() for cell in row.cells
                    )

                    if row_text:
                        slide_text.append(row_text)

        final_text = "\n".join(slide_text)

        if final_text:

            extracted_pages.append({
                "text": final_text,
                "metadata": {
                    "source": file.name,
                    "page": slide_number,
                    "file_type": "PowerPoint",
                    "location_type": "slide"
                }
            })

    return extracted_pages


# --------------------------------
# MAIN DOCUMENT PROCESSOR
# --------------------------------

def extract_document(file):

    extension = file.name.lower().split(".")[-1]

    if extension == "pdf":

        return extract_pdf(file)

    elif extension == "docx":

        return extract_word(file)

    elif extension == "pptx":

        return extract_powerpoint(file)

    else:

        raise ValueError(
            "Unsupported document format."
        )
