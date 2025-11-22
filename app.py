import streamlit as st
from openai import OpenAI
import os
from rag import cargar_pdfs_y_crear_vectorstore, buscar_contexto

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

st.set_page_config(page_title="Chatbot Seguridad", page_icon="🔐", layout="wide")

st.title("🔐 Chatbot de Normativa de Seguridad – (RAG + GPT-4o-mini)")

# ----------------------------
# ESTADO DEL CHAT
# ----------------------------
if "mensajes" not in st.session_state:
    st.session_state.mensajes = []


def agregar_mensaje(role, content):
    st.session_state.mensajes.append({"role": role, "content": content})


# ----------------------------
# MENÚ LATERAL
# ----------------------------
menu = st.sidebar.selectbox("Opciones", ["Chat", "Cargar PDFs"])

# ----------------------------
# MODO CHAT
# ----------------------------
if menu == "Chat":
    st.write("### Chat")

    # Mostrar historial
    for msg in st.session_state.mensajes:
        if msg["role"] == "user":
            st.chat_message("user").write(msg["content"])
        else:
            st.chat_message("assistant").write(msg["content"])

    # Entrada de usuario
    pregunta = st.chat_input("Escribe tu pregunta aquí…")

    if pregunta:
        agregar_mensaje("user", pregunta)

        with st.chat_message("assistant"):
            with st.spinner("Buscando en la normativa..."):
                contexto = buscar_contexto(pregunta)

            prompt = f"""
Responde SOLO usando este contexto (RAG). 
Si la información no aparece en los documentos, responde:
"No existe información en los documentos."

### CONTEXTO
{contexto}

### PREGUNTA
{pregunta}

### RESPUESTA
"""

            respuesta = client.responses.create(
                model="gpt-4o-mini",
                input=[{"role": "user", "content": prompt}]
            )

            texto = respuesta.output_text
            st.write(texto)

            agregar_mensaje("assistant", texto)


# ----------------------------
# MODO CARGA DE PDFs
# ----------------------------
else:
    st.write("### Cargar e Indexar Documentos")
    st.write("Coloca tus PDFs dentro de la carpeta **docs/**")

    if st.button("Indexar documentos"):
        with st.spinner("Procesando…"):
            resultado = cargar_pdfs_y_crear_vectorstore()
        st.success(resultado)
