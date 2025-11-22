import os
import chromadb
from chromadb.config import Settings
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

CHROMA_PATH = "vector_store"

def cargar_pdfs_y_crear_vectorstore():
    if not os.path.exists("docs"):
        return "La carpeta 'docs' no existe."

    pdf_files = [f for f in os.listdir("docs") if f.endswith(".pdf")]
    if not pdf_files:
        return "No hay PDFs dentro de la carpeta docs/."

    client = chromadb.PersistentClient(path=CHROMA_PATH)
    collection = client.get_or_create_collection(
        name="normativa",
        metadata={"hnsw:space": "cosine"}
    )

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,        # tamaño más pequeño, más preciso
        chunk_overlap=200,
        separators=["\n\n", "\n", ".", " ", ""]
    )

    for pdf in pdf_files:
        loader = PyPDFLoader(os.path.join("docs", pdf))
        pages = loader.load()

        for page_num, page in enumerate(pages):
            chunks = splitter.split_text(page.page_content)
            for i, chunk in enumerate(chunks):
                collection.add(
                    documents=[chunk],
                    ids=[f"{pdf}_{page_num}_{i}"]
                )

    return "Indexación completa."


def buscar_contexto(pregunta, n=5):
    """Busca chunks relevantes usando Chroma."""
    client = chromadb.PersistentClient(path=CHROMA_PATH)

    try:
        collection = client.get_collection("normativa")
    except:
        return ""

    results = collection.query(
        query_texts=[pregunta],
        n_results=n
    )

    documentos = results.get("documents", [[]])[0]

    return "\n\n".join(documentos)
