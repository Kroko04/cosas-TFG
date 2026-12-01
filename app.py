import chainlit as cl
from chainlit.input_widget import Select, Slider

from rag.retriever import hybrid_search
from rag.llm import stream_answer


@cl.on_chat_start
async def on_chat_start():
    settings = await cl.ChatSettings(
        [
            Select(
                id="category",
                label="Filtro de categoría (JSONB)",
                values=["todas", "evaluacion", "tfg", "permanencia", "creditos"],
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

    await cl.Message(
        content=(
            "Asistente RAG listo. Puedes preguntar sobre evaluación, TFG, permanencia o créditos.\n"
            "Usa el icono de ajustes junto al cuadro de texto para filtrar por categoría JSONB o variar `alpha`."
        )
    ).send()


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
        label = f"[{idx}] {meta.get('source', 'doc')} ({meta.get('article', 's/a')}, pág. {meta.get('page', '?')})"
        source_labels.append(label)
        body = (
            f"Categoría: {meta.get('category', '-')} | "
            f"Coseno: {ch['cosine_sim']:.3f} | "
            f"FTS: {ch['lex_score']:.3f} | "
            f"RRF: {ch['rrf_score']:.4f}\n\n"
            f"{ch['content']}"
        )
        source_elements.append(cl.Text(name=label, content=body, display="side"))

    msg = cl.Message(content="", elements=source_elements)
    await msg.send()

    async for token in stream_answer(message.content, chunks):
        await msg.stream_token(token)

    await msg.stream_token("\n\n**Fuentes recuperadas:** " + " · ".join(source_labels))
    await msg.update()