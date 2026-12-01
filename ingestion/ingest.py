import json
from pathlib import Path
from langchain_text_splitters import RecursiveCharacterTextSplitter

from db.connection import get_connection
from rag.embeddings import embed_texts

DATASET_PATH = Path("data/normativa_sample.json")
BATCH_SIZE = 8

splitter = RecursiveCharacterTextSplitter(
    chunk_size=700,
    chunk_overlap=100,
    length_function=len,
    separators=["\n\n", "\n", ".", " ", ""],
)


def ingest_json(dataset_path: Path = DATASET_PATH) -> None:
    raw_docs = json.loads(dataset_path.read_text(encoding="utf-8"))
    chunks_data: list[tuple[str, dict]] = []

    for doc in raw_docs:
        base_meta = doc.get("metadata", {})
        for idx, chunk in enumerate(splitter.split_text(doc["content"])):
            meta = {**base_meta, "chunk_index": idx}
            chunks_data.append((chunk, meta))

    if not chunks_data:
        print("El dataset está vacío.")
        return

    print(f"Generando embeddings para {len(chunks_data)} fragmentos con Ollama...")
    vectors: list[list[float]] = []
    for start in range(0, len(chunks_data), BATCH_SIZE):
        batch_texts = [c[0] for c in chunks_data[start : start + BATCH_SIZE]]
        vectors.extend(embed_texts(batch_texts))

    domains = {m.get("domain") for _, m in chunks_data if m.get("domain")}

    with get_connection() as conn:
        with conn.cursor() as cur:
            for domain in domains:
                cur.execute(
                    "DELETE FROM documents WHERE metadata->>'domain' = %s",
                    (domain,),
                )

            rows = [
                (text, json.dumps(meta, ensure_ascii=False), json.dumps(vec))
                for (text, meta), vec in zip(chunks_data, vectors)
            ]
            cur.executemany(
                """
                INSERT INTO documents (content, metadata, embedding)
                VALUES (%s, %s::jsonb, %s::vector)
                """,
                rows,
            )
            conn.commit()

    print(f"Ingesta completada: {len(rows)} fragmentos insertados en PostgreSQL.")


if __name__ == "__main__":
    ingest_json()