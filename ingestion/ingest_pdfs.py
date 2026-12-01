import json
from pathlib import Path
from pypdf import PdfReader

from config.loader import load_config, resolve_profile
from db.connection import get_connection
from ingestion.chunker import chunk_document
from rag.embeddings import embed_texts

DOCS_DIR = Path("docs")
SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md"}
BATCH_SIZE = 8


def extract_pages(file_path: Path) -> list[tuple[int, str]]:
    suffix = file_path.suffix.lower()
    if suffix == ".pdf":
        reader = PdfReader(str(file_path))
        return [
            (idx, text)
            for idx, page in enumerate(reader.pages, start=1)
            if (text := (page.extract_text() or "").strip())
        ]
    if suffix in {".txt", ".md"}:
        text = file_path.read_text(encoding="utf-8", errors="replace").strip()
        return [(1, text)] if text else []
    return []


def infer_category(file_path: Path, root: Path) -> str:
    return file_path.parent.name.lower() if file_path.parent != root else "general"


def ingest_directory(docs_dir: Path = DOCS_DIR) -> None:
    cfg = load_config()
    domain = cfg.get("assistant", {}).get("domain", "general")

    files = sorted(
        p for p in docs_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    )
    if not files:
        print(f"No hay documentos compatibles en '{docs_dir.resolve()}'.")
        return

    with get_connection() as conn:
        with conn.cursor() as cur:
            for file_path in files:
                profile_name, profile = resolve_profile(file_path.name, cfg)
                category = infer_category(file_path, docs_dir)
                print(f"\nProcesando: {file_path.name} | perfil={profile_name} | categoría={category}")

                pages = extract_pages(file_path)
                chunks = chunk_document(pages, profile)
                if not chunks:
                    print(f"  Sin texto extraíble en {file_path.name}.")
                    continue

                vectors: list[list[float]] = []
                for start in range(0, len(chunks), BATCH_SIZE):
                    batch = [c.content for c in chunks[start : start + BATCH_SIZE]]
                    vectors.extend(embed_texts(batch))

                cur.execute("DELETE FROM documents WHERE metadata->>'source' = %s", (file_path.name,))

                header_key = profile.get("header_field_name", "section")
                rows = []
                for idx, (ch, vec) in enumerate(zip(chunks, vectors)):
                    meta = {
                        "source": file_path.name,
                        "category": category,
                        "section": ch.section,
                        header_key: ch.header,
                        "header": ch.header,
                        "page": ch.page_start,
                        "page_end": ch.page_end,
                        "chunk_index": idx,
                        "token_count": ch.token_count,
                        "split_level": ch.split_level,
                        "chunk_profile": profile_name,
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
                print(f"  Insertados {len(rows)} chunks ({len(pages)} páginas).")


if __name__ == "__main__":
    ingest_directory()