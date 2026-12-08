import os
import shutil
import chainlit as cl
from document_processor import DocumentProcessor
from database import Database
from config import Config
from utils import LLMHelper

db = Database()

# Process documents
dp = DocumentProcessor()
added, updated, removed = dp.process_documents(db)
print(f"Document sync complete: {added} added, {updated} updated, {removed} removed")


@cl.action_callback("db_stats")
async def on_db_stats(action: cl.Action):
    actions = [
        cl.Action(
            name="db_stats",
            icon="mouse-pointer-click",
            payload={"value": "db_stats"},
            label="Ricalcola Statistiche Database",
        ),
    ]
    db_info = db.get_stats()
    response = await LLMHelper.get_db_stats(db_info)
    await cl.Message(content=response, actions=actions).send()


@cl.action_callback("db_reindex")
async def on_db_reindex(action: cl.Action):
    added, updated, removed = dp.process_documents(db)
    message = f"DB reindicizzato con successo. Document sync complete: {added} added, {updated} updated, {removed} removed"
    await cl.Message(message).send()


@cl.action_callback("db_remove")
async def on_db_remove(action: cl.Action):
    db.delete_collection()
    message = "Il database e' stato completamente rimosso. E' necessario lanciare il reindex."
    await cl.Message(message).send()


@cl.on_chat_start
async def start():
    actions = [
        cl.Action(
            name="db_stats",
            icon="mouse-pointer-click",
            payload={"value": "db_stats"},
            label="Statistiche Database",
        ),
        cl.Action(
            name="db_reindex",
            icon="mouse-pointer-click",
            payload={"value": "db_reindex"},
            label="Reindex Database",
        ),
        cl.Action(
            name="db_remove",
            icon="mouse-pointer-click",
            payload={"value": "db_remove"},
            label="Svuota completamente il Database",
        ),
    ]

    await cl.Message(content="Informazioni del sistema:", actions=actions).send()

    cl.user_session.set(
        "messages",
        [
            {
                "role": "system",
                "content": """
                    Sei un assistente specializzato nel mondo HR, rispondi in modo professionale, sintetico e pragmatico.
                    Il tuo ruolo è individuare il candidato ideale rispetto alle richieste dell'utente.
                """,
            }
        ],
    )


async def _process_and_index_file(file_path: str, file_name: str) -> str:
    """Elabora e indicizza il documento, restituendo un messaggio di esito."""
    db.remove_document_by_source(file_name)
    documents, metadatas, ids = dp.process_single_document(file_path)
    if documents:
        db.add_documents(documents, metadatas, ids)
        return f"File '{file_name}' caricato e indicizzato con successo."
    return f"Errore nel processare il file '{file_name}'."


async def _file_upload(file) -> str:
    file_name = file.name
    src_file_path = file.path
    dst_file_path = os.path.join(Config.DOCUMENTS_DIR, file_name)
    os.makedirs(Config.DOCUMENTS_DIR, exist_ok=True)
    shutil.move(src_file_path, dst_file_path)

    return await _process_and_index_file(dst_file_path, file_name)


@cl.on_message
async def handle_message(message: cl.Message):
    if message.elements:
        await cl.Message(content="Caricamento e indicizzazione documenti").send()

        files = [
            file
            for file in message.elements
            if file.name.lower().endswith(tuple(DocumentProcessor.SUPPORTED_EXTENSIONS))
        ]

        if files:
            results = [await _file_upload(file) for file in files]
        else:
            results = ["Nessun file caricato"]

        result_message = "\n".join(results)
        await cl.Message(content=result_message).send()
        await cl.Message(content=f"Caricati {len(files)} file").send()

    user_question = message.content
    results = db.query(user_question)

    try:
        filename = results["metadatas"][0][0]["source"]
    except Exception as e:
        error_message = f"Nessun documento trovato nel database: {str(e)}"
        await cl.Message(content=error_message).send()
        return

    candidate_info = DocumentProcessor.read_first_lines(
        os.path.join(Config.DOCUMENTS_DIR, filename), 10
    )
    if not candidate_info:
        candidate_info = results["documents"][0][0][:500]

    context = f"CONTESTO: nome file {filename} ecco il paragrafo piu' significativo: {results['documents'][0][0]}, ecco la parte iniziale del file con le informazioni del candidato: {candidate_info}"

    prompt = LLMHelper.create_prompt(context, user_question)

    messages = cl.user_session.get("messages", [])
    messages.append({"role": "user", "content": prompt})

    response_message = cl.Message(content="")
    await response_message.send()

    try:
        stream = LLMHelper.chat(messages)

        for chunk in stream:
            await response_message.stream_token(
                str(chunk.choices[0].delta.content or "")
            )

        messages.append({"role": "assistant", "content": response_message.content})
        await response_message.update()

    except Exception as e:
        error_message = f"An error occurred: {str(e)}"
        await cl.Message(content=error_message).send()
        print(error_message)

    cl.user_session.set("messages", messages)