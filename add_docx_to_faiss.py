from pathlib import Path

from docx import Document as WordDocument

from langchain_core.documents import Document

from langchain_text_splitters import (
    RecursiveCharacterTextSplitter
)

from langchain_huggingface import HuggingFaceEmbeddings

from langchain_community.vectorstores import FAISS


# ==========================================
# STEP 1: CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

DOCX_PATH = (
    BASE_DIR / "documents" / "GenAIwith_Databricks.docx"
)

# Existing FAISS database from Project 3
OLD_FAISS_PATH = Path(
    r"D:\vscode\project_3_RAG_For_All_Docs\vector_db\faiss_index"
)

# New FAISS database for Project 4
NEW_FAISS_PATH = BASE_DIR / "vector_db" / "faiss_index"


# ==========================================
# STEP 2: READ WORD DOCUMENT
# ==========================================

if not DOCX_PATH.is_file():
    raise FileNotFoundError(DOCX_PATH)

word_doc = WordDocument(str(DOCX_PATH))

paragraphs = [
    paragraph.text
    for paragraph in word_doc.paragraphs
    if paragraph.text.strip()
]

# Include table contents
for table in word_doc.tables:
    for row in table.rows:
        paragraphs.append(
            " | ".join(cell.text for cell in row.cells)
        )

text = "\n".join(paragraphs)

if not text.strip():
    raise ValueError(
        "No readable text found in Word document."
    )

print("DOCX loaded:", DOCX_PATH.name)
print("Characters extracted:", len(text))


# ==========================================
# STEP 3: CREATE LANGCHAIN DOCUMENT
# ==========================================

documents = [
    Document(
        page_content=text,
        metadata={
            "source": str(DOCX_PATH),
            "filename": DOCX_PATH.name,
            "file_type": ".docx"
        }
    )
]


# ==========================================
# STEP 4: SPLIT DOCUMENT
# ==========================================

splitter = RecursiveCharacterTextSplitter(
    chunk_size=2000,
    chunk_overlap=500
)

chunks = splitter.split_documents(documents)

print("New DOCX chunks:", len(chunks))


# ==========================================
# STEP 5: INITIALIZE EMBEDDINGS
# ==========================================

embedding = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)


# ==========================================
# STEP 6: LOAD EXISTING FAISS INDEX
# ==========================================

if not (
    (OLD_FAISS_PATH / "index.faiss").is_file()
    and
    (OLD_FAISS_PATH / "index.pkl").is_file()
):
    raise FileNotFoundError(
        f"Existing FAISS index missing: {OLD_FAISS_PATH}"
    )

vector_store = FAISS.load_local(
    str(OLD_FAISS_PATH),
    embedding,
    allow_dangerous_deserialization=True
)

# Only load FAISS indexes you created and trust.


# ==========================================
# STEP 7: ADD NEW DOCX CHUNKS
# ==========================================

vector_store.add_documents(chunks)

print("DOCX chunks added to FAISS.")


# ==========================================
# STEP 8: SAVE UPDATED INDEX
# ==========================================

vector_store.save_local(str(NEW_FAISS_PATH))

print("Updated FAISS index saved:", NEW_FAISS_PATH)

print("Total vectors:", vector_store.index.ntotal)