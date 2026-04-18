import os
import re
from typing import List, Dict, Tuple

import streamlit as st
from dotenv import load_dotenv
from groq import Groq
from pypdf import PdfReader


st.set_page_config(
    page_title="Chatbot de PDFs",
    page_icon="📄",
    layout="wide"
)

st.title("📄 Analizador de documentos PDF")
st.caption("Sube uno o varios PDFs y haz preguntas sobre su contenido.")


load_dotenv()

api_key = os.getenv("GROQ_API_KEY") or st.secrets.get("GROQ_API_KEY")

if not api_key:
    st.error("No se encontró GROQ_API_KEY. Agrega tu clave en .env o en Streamlit Secrets.")
    st.stop()

client = Groq(api_key=api_key)


if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "documents" not in st.session_state:
    st.session_state.documents = []

if "chunks" not in st.session_state:
    st.session_state.chunks = []

if "processed_files" not in st.session_state:
    st.session_state.processed_files = []


def normalize_text(text: str) -> str:
    """Limpia espacios excesivos y caracteres raros."""
    if not text:
        return ""
    text = text.replace("\x00", " ")
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def extract_text_from_pdf(uploaded_file) -> List[Dict]:
    """
    Extrae texto página por página desde un PDF.
    Retorna una lista de dicts con:
    - source: nombre del archivo
    - page: número de página
    - text: contenido de la página
    """
    pages_data = []
    reader = PdfReader(uploaded_file)

    for i, page in enumerate(reader.pages, start=1):
        try:
            text = page.extract_text()
        except Exception:
            text = ""

        text = normalize_text(text)

        if text:
            pages_data.append({
                "source": uploaded_file.name,
                "page": i,
                "text": text
            })

    return pages_data


def chunk_text(page_text: str, chunk_size: int = 1200, overlap: int = 200) -> List[str]:
    """
    Divide texto en fragmentos solapados.
    """
    chunks = []
    start = 0
    text_length = len(page_text)

    while start < text_length:
        end = start + chunk_size
        chunk = page_text[start:end]
        if chunk.strip():
            chunks.append(chunk.strip())
        start += max(chunk_size - overlap, 1)

    return chunks


def build_chunks(documents: List[Dict], chunk_size: int = 1200, overlap: int = 200) -> List[Dict]:
    """
    Construye chunks con metadatos.
    """
    all_chunks = []

    for doc in documents:
        text_chunks = chunk_text(doc["text"], chunk_size=chunk_size, overlap=overlap)
        for idx, chunk in enumerate(text_chunks, start=1):
            all_chunks.append({
                "source": doc["source"],
                "page": doc["page"],
                "chunk_id": idx,
                "text": chunk
            })

    return all_chunks


def tokenize(text: str) -> List[str]:
    """
    Tokenización simple.
    """
    return re.findall(r"\b[a-zA-ZáéíóúÁÉÍÓÚñÑ0-9]+\b", text.lower())


def score_chunk(question: str, chunk: str) -> int:
    """
    Puntaje simple por coincidencia de palabras.
    Se puede mejorar, pero funciona bien para una demo académica.
    """
    question_tokens = tokenize(question)
    chunk_tokens = tokenize(chunk)

    if not question_tokens or not chunk_tokens:
        return 0

    chunk_token_set = set(chunk_tokens)

    score = 0
    for token in question_tokens:
        if token in chunk_token_set:
            score += 3

    q_lower = question.lower()
    c_lower = chunk.lower()
    if q_lower in c_lower:
        score += 10

    for token in question_tokens:
        if len(token) >= 6 and token in chunk_token_set:
            score += 2

    return score


def retrieve_relevant_chunks(question: str, chunks: List[Dict], top_k: int = 5) -> List[Dict]:
    """
    Recupera los chunks más relevantes según scoring simple.
    """
    scored = []

    for chunk in chunks:
        score = score_chunk(question, chunk["text"])
        if score > 0:
            scored.append((score, chunk))

    scored.sort(key=lambda x: x[0], reverse=True)

    top_chunks = [item[1] for item in scored[:top_k]]
    return top_chunks


def build_context(retrieved_chunks: List[Dict]) -> str:
    """
    Construye contexto textual con referencias.
    """
    context_parts = []

    for idx, chunk in enumerate(retrieved_chunks, start=1):
        context_parts.append(
            f"[Fuente {idx}] Archivo: {chunk['source']} | Página: {chunk['page']}\n"
            f"{chunk['text']}"
        )

    return "\n\n".join(context_parts)


def ask_groq(question: str, context: str, model_name: str, temperature: float) -> str:
    """
    Envía pregunta + contexto a Groq.
    """
    system_prompt = """
Eres un asistente especializado en análisis de documentos PDF.

Reglas obligatorias:
1. Responde únicamente usando la información del contexto proporcionado.
2. Si la respuesta no está en el contexto, di claramente:
   "No encontré esa información en los documentos proporcionados."
3. No inventes datos.
4. Cuando sea posible, menciona la fuente usando este formato:
   (Archivo: NOMBRE, página X)
5. Sé claro, preciso y bien estructurado.
"""

    user_prompt = f"""
Pregunta del usuario:
{question}

Contexto de los documentos:
{context}
"""

    response = client.chat.completions.create(
        model=model_name,
        messages=[
            {"role": "system", "content": system_prompt.strip()},
            {"role": "user", "content": user_prompt.strip()},
        ],
        temperature=temperature,
    )

    return response.choices[0].message.content.strip()


def reset_chat():
    st.session_state.chat_history = []


def reset_documents():
    st.session_state.documents = []
    st.session_state.chunks = []
    st.session_state.processed_files = []
    st.session_state.chat_history = []


with st.sidebar:
    st.header("⚙️ Configuración")

    model_name = st.selectbox(
        "Modelo Groq",
        options=[
            "llama-3.1-8b-instant",
            "llama-3.3-70b-versatile",
        ],
        index=0
    )

    temperature = st.slider(
        "Temperatura",
        min_value=0.0,
        max_value=1.0,
        value=0.2,
        step=0.1
    )

    top_k = st.slider(
        "Cantidad de fragmentos usados como contexto",
        min_value=1,
        max_value=8,
        value=5,
        step=1
    )

    chunk_size = st.slider(
        "Tamaño de fragmento",
        min_value=500,
        max_value=2000,
        value=1200,
        step=100
    )

    overlap = st.slider(
        "Solapamiento entre fragmentos",
        min_value=50,
        max_value=500,
        value=200,
        step=50
    )

    st.markdown("---")

    if st.button("🧹 Limpiar chat", use_container_width=True):
        reset_chat()
        st.rerun()

    if st.button("🗑️ Reiniciar documentos", use_container_width=True):
        reset_documents()
        st.rerun()

    st.markdown("---")
    st.info(
        "Para Streamlit Cloud, configura `GROQ_API_KEY` en Secrets."
    )


uploaded_files = st.file_uploader(
    "Sube uno o varios archivos PDF",
    type=["pdf"],
    accept_multiple_files=True
)

if uploaded_files:
    current_file_names = [file.name for file in uploaded_files]

    if current_file_names != st.session_state.processed_files:
        with st.spinner("Procesando PDFs..."):
            documents = []

            for uploaded_file in uploaded_files:
                extracted_pages = extract_text_from_pdf(uploaded_file)
                documents.extend(extracted_pages)

            chunks = build_chunks(
                documents,
                chunk_size=chunk_size,
                overlap=overlap
            )

            st.session_state.documents = documents
            st.session_state.chunks = chunks
            st.session_state.processed_files = current_file_names

        st.success(f"Se procesaron {len(uploaded_files)} archivo(s) y {len(st.session_state.chunks)} fragmento(s).")


col1, col2 = st.columns([2, 1])

with col1:
    st.subheader("💬 Chat")
with col2:
    if st.session_state.documents:
        total_pages = len(st.session_state.documents)
        total_chunks = len(st.session_state.chunks)
        st.metric("Páginas extraídas", total_pages)
        st.metric("Fragmentos generados", total_chunks)


for msg in st.session_state.chat_history:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])


user_question = st.chat_input("Haz una pregunta sobre el contenido de tus PDFs...")

if user_question:
    if not st.session_state.chunks:
        st.warning("Primero debes subir al menos un PDF procesable.")
        st.stop()

    st.session_state.chat_history.append({"role": "user", "content": user_question})
    with st.chat_message("user"):
        st.markdown(user_question)

    retrieved_chunks = retrieve_relevant_chunks(
        question=user_question,
        chunks=st.session_state.chunks,
        top_k=top_k
    )

    if not retrieved_chunks:
        assistant_reply = "No encontré información relevante en los documentos proporcionados para responder esa pregunta."
    else:
        context = build_context(retrieved_chunks)

        try:
            with st.spinner("Consultando el modelo..."):
                assistant_reply = ask_groq(
                    question=user_question,
                    context=context,
                    model_name=model_name,
                    temperature=temperature
                )
        except Exception as e:
            assistant_reply = f"Ocurrió un error al consultar Groq: `{e}`"

    with st.chat_message("assistant"):
        st.markdown(assistant_reply)

        if retrieved_chunks:
            with st.expander("Ver fragmentos usados como contexto"):
                for idx, chunk in enumerate(retrieved_chunks, start=1):
                    st.markdown(
                        f"**Fuente {idx}** — Archivo: `{chunk['source']}` | Página: **{chunk['page']}**"
                    )
                    st.write(chunk["text"])
                    st.markdown("---")

    st.session_state.chat_history.append({"role": "assistant", "content": assistant_reply})


if st.session_state.documents:
    st.markdown("---")
    st.subheader("📚 Documentos cargados")

    files_summary = {}
    for doc in st.session_state.documents:
        files_summary.setdefault(doc["source"], 0)
        files_summary[doc["source"]] += 1

    for file_name, num_pages in files_summary.items():
        st.markdown(f"- **{file_name}**: {num_pages} página(s) con texto extraído")
