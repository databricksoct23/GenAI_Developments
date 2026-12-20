from pathlib import Path
import csv
import json

from bs4 import BeautifulSoup
from docx import Document as WordDocument
from openpyxl import load_workbook
from pptx import Presentation
from pypdf import PdfReader

from langchain_core.documents import Document


def extract_text(file_path):

    extension = file_path.suffix.lower()

    # PDF
    if extension == ".pdf":

        reader = PdfReader(str(file_path))

        text = "\n".join(
            page.extract_text() or ""
            for page in reader.pages
        )

    # Word
    elif extension == ".docx":

        doc = WordDocument(str(file_path))

        text = "\n".join(
            paragraph.text
            for paragraph in doc.paragraphs
        )

        # Read Word tables too
        for table in doc.tables:
            for row in table.rows:
                text += "\n" + " | ".join(
                    cell.text for cell in row.cells
                )

    # Excel
    elif extension == ".xlsx":

        workbook = load_workbook(
            str(file_path),
            read_only=True,
            data_only=True
        )

        rows = []

        for sheet in workbook.worksheets:

            rows.append(f"Worksheet: {sheet.title}")

            for row in sheet.iter_rows(values_only=True):

                line = " | ".join(
                    str(value) if value is not None else ""
                    for value in row
                )

                if line.strip(" |"):
                    rows.append(line)

        workbook.close()
        text = "\n".join(rows)

    # CSV
    elif extension == ".csv":

        with open(
            file_path,
            encoding="utf-8-sig",
            newline=""
        ) as file:

            reader = csv.reader(file)

            text = "\n".join(
                " | ".join(row)
                for row in reader
            )

    # PowerPoint
    elif extension == ".pptx":

        presentation = Presentation(str(file_path))

        slides_text = []

        for slide_number, slide in enumerate(
            presentation.slides,
            start=1
        ):

            slides_text.append(
                f"Slide {slide_number}"
            )

            for shape in slide.shapes:

                if shape.has_text_frame:
                    slides_text.append(shape.text)

                if shape.has_table:
                    for row in shape.table.rows:
                        slides_text.append(
                            " | ".join(
                                cell.text
                                for cell in row.cells
                            )
                        )

        text = "\n".join(slides_text)

    # Text and Markdown
    elif extension in [".txt", ".md"]:

        text = file_path.read_text(
            encoding="utf-8"
        )

    # JSON
    elif extension == ".json":

        with open(
            file_path,
            encoding="utf-8"
        ) as file:

            data = json.load(file)

        text = json.dumps(
            data,
            indent=2,
            ensure_ascii=False
        )

    # HTML
    elif extension in [".html", ".htm"]:

        html = file_path.read_text(
            encoding="utf-8"
        )

        soup = BeautifulSoup(
            html,
            "html.parser"
        )

        for element in soup(
            ["script", "style"]
        ):
            element.decompose()

        text = soup.get_text(
            separator="\n",
            strip=True
        )

    else:
        return None

    return text


def load_all_documents(folder_path):

    folder = Path(folder_path)

    if not folder.is_dir():
        raise FileNotFoundError(
            f"Document folder not found: {folder}"
        )

    supported_extensions = {
        ".pdf", ".docx", ".xlsx",
        ".csv", ".pptx", ".txt",
        ".md", ".json", ".html", ".htm"
    }

    documents = []

    for file_path in folder.rglob("*"):

        if not file_path.is_file():
            continue

        if file_path.suffix.lower() not in supported_extensions:
            continue

        try:

            text = extract_text(file_path)

            if text and text.strip():

                documents.append(
                    Document(
                        page_content=text,
                        metadata={
                            "source": str(file_path),
                            "filename": file_path.name,
                            "file_type": file_path.suffix.lower()
                        }
                    )
                )

                print("Loaded:", file_path.name)

            else:
                print("No extractable text:", file_path.name)

        except Exception as error:

            print(
                f"Error loading {file_path.name}: {error}"
            )

    return documents