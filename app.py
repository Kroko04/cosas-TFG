import chainlit as cl


@cl.on_chat_start
async def on_chat_start():
    await cl.Message(
        content="Paso 1 completado: Chainlit está corriendo dentro de Docker."
    ).send()