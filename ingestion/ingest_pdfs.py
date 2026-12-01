import json
from pathlib import Path
from pypdf import PdfReader

from db.connection import get_connection
from ingestion.chunker import chunk_legal_document
from rag.embeddings import embed_texts

DOCS_DIR = Path("docs")
BATCH_SIZE = 8


def extract_pdf_pages(pdf_path: Path) -> list[tuple[int, str]]:
    reader = PdfReader(str(pdf_path))
    pages = []
    for idx, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        if text.strip():
            pages.append((idx, text))
    return pages


def infer_category(pdf_path: Path, root: Path) -> str:
    # Si está en docs/<subcarpeta>/archivo.pdf, usa el nombre de la subcarpeta
    if pdf_path.parent != root:
        return pdf_path.parent.name.lower()
    name = pdf_path.stem.lower()
    for key in ("evaluacion", "tfg", "permanencia", "egela", "creditos"):
        if key in name:
            return key
    return "normativa"


def ingest_pdfs(
    docs_dir: Path = DOCS_DIR,
    domain: str = "normativa_ehu",
    max_tokens: int = 240,
    overlap_tokens: int = 25,
) -> None:
    pdf_files = sorted(docs_dir.rglob("*.pdf"))
    if not pdf_files:
        print(f"No hay archivos PDF en '{docs_dir.resolve()}'.")
        return

    with get_connection() as conn:
        with conn.cursor() as cur:
            for pdf_path in pdf_files:
                print(f"\nProcesando PDF: {pdf_path.name}")
                pages = extract_pdf_pages(pdf_path)
                chunks = chunk_legal_document(
                    pages,
                    max_tokens=max_tokens,
                    overlap_tokens=overlap_tokens,
                )
                if not chunks:
                    print(f"  Sin texto extraíble en {pdf_path.name} (¿PDF escaneado como imagen?).")
                    continue

                category = infer_category(pdf_path, docs_dir)
                print(f"  Páginas leídas: {len(pages)} | Chunks generados: {len(chunks)} | Categoría: {category}")

                vectors: list[list[float]] = []
                for start in range(0, len(chunks), BATCH_SIZE):
                    batch = [c.content for c in chunks[start : start + BATCH_SIZE]]
                    vectors.extend(embed_texts(batch))

                cur.execute(
                    "DELETE FROM documents WHERE metadata->>'source' = %s",
                    (pdf_path.name,),
                )

                rows = []
                for idx, (ch, vec) in enumerate(zip(chunks, vectors)):
                    meta = {
                        "source": pdf_path.name,
                        "category": category,
                        "section": ch.section,
                        "article": ch.article,
                        "page": ch.page_start,
                        "page_end": ch.page_end,
                        "chunk_index": idx,
                        "token_count": ch.token_count,
                        "split_level": ch.split_level,
                        "domain": domain,
                    }
                    rows.append((ch.content, json.dumps(meta, ensure_ascii=False), json.dumps(vec)))

                cur.executemany(
                    """
                    INSERT INTO documents (content, metadata, embedding)
                    VALUES (%s, %s::jsonb, %s::vector)
                    """,
                    rows,
                )
                conn.commit()
                print(f"  Insertados {len(rows)} chunks de {pdf_path.name}.")


if __name__ == "__main__":
    ingest_pdfs()