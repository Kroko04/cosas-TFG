import chainlit as cl
from chainlit.input_widget import Select, Slider

from config.loader import load_config
from db.connection import get_connection
from rag.retriever import hybrid_search
from rag.llm import stream_answer, expand_citations


def get_available_categories() -> list[str]:
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT DISTINCT metadata->>'category' FROM documents "
                "WHERE metadata->>'category' IS NOT NULL ORDER BY 1"
            )
            cats = [r[0] for r in cur.fetchall()]
    return ["todas"] + cats


@cl.on_chat_start
async def on_chat_start():
    cfg = load_config()
    categories = await cl.make_async(get_available_categories)()

    settings = await cl.ChatSettings(
        [
            Select(
                id="category",
                label="Filtro de categoría (JSONB)",
                values=categories,
                initial_index=0,
            ),
            Slider(
                id="alpha",
                label="Peso semántico vs léxico (1.0 = solo vector, 0.0 = solo FTS)",
                initial=0.5,
                min=0.0,
                max=1.0,
                step=0.1,
            ),
            Slider(
                id="top_k",
                label="Número de fragmentos (Top-K)",
                initial=4,
                min=1,
                max=8,
                step=1,
            ),
        ]
    ).send()
    cl.user_session.set("settings", settings)

    welcome = cfg.get("assistant", {}).get(
        "welcome_message",
        "Asistente documental RAG listo. Hazme cualquier pregunta sobre los documentos cargados.",
    )
    await cl.Message(content=welcome).send()


@cl.on_settings_update
async def on_settings_update(settings: dict):
    cl.user_session.set("settings", settings)


@cl.on_message
async def on_message(message: cl.Message):
    settings = cl.user_session.get("settings") or {}
    category = settings.get("category", "todas")
    alpha = float(settings.get("alpha", 0.5))
    top_k = int(settings.get("top_k", 4))

    metadata_filter = None if category == "todas" else {"category": category}

    async with cl.Step(name="Recuperación híbrida (pgvector + FTS)") as step:
        chunks = await cl.make_async(hybrid_search)(
            query=message.content,
            top_k=top_k,
            alpha=alpha,
            metadata_filter=metadata_filter,
        )
        filtro_txt = f" | filtro={category}" if metadata_filter else ""
        step.output = f"Recuperados {len(chunks)} fragmentos (alpha={alpha:.1f}{filtro_txt})."

    if not chunks:
        await cl.Message(
            content="No se encontraron fragmentos relevantes con los filtros actuales."
        ).send()
        return

    source_elements = []
    source_labels = []
    for idx, ch in enumerate(chunks, start=1):
        meta = ch["metadata"]
        header = meta.get("header") or meta.get("article") or meta.get("section") or "General"
        label = f"[{idx}] {meta.get('source', 'doc')} ({header}, pág. {meta.get('page', '?')})"
        source_labels.append(label)
        body = (
            f"Categoría: {meta.get('category', '-')} | "
            f"Perfil: {meta.get('chunk_profile', '-')} ({meta.get('split_level', '-')})\n"
            f"Coseno: {ch['cosine_sim']:.3f} | "
            f"FTS: {ch['lex_score']:.3f} | "
            f"RRF: {ch['rrf_score']:.4f}\n\n"
            f"{ch['content']}"
        )
        source_elements.append(cl.Text(name=label, content=body, display="side"))

    msg = cl.Message(content="", elements=source_elements)
    await msg.send()

    full_response = ""
    async for token in stream_answer(message.content, chunks):
        full_response += token
        await msg.stream_token(token)

    msg.content = (
        expand_citations(full_response, chunks)
        + "\n\n**Fuentes recuperadas:** "
        + " · ".join(source_labels)
    )
    await msg.update()