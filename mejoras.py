# app_dinamico.py
# Objetivo: Plataforma RAG universal optimizada y de alta velocidad

import streamlit as st
import tempfile
import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_ollama import OllamaLLM

st.set_page_config(page_title="Lector Universal IA", page_icon="📚", layout="wide")

# --- 1. PRE-CALENTAR EL MOTOR (Se ejecuta inmediatamente al arrancar la web) ---
# Almacenamos los modelos en la memoria RAM global una sola vez en la vida de la app
@st.cache_resource(show_spinner=False)
def cargar_modelos_base():
    modelo_emb = HuggingFaceEmbeddings(model_name="paraphrase-multilingual-MiniLM-L12-v2")
    llm = OllamaLLM(model="llama3.2") # Usando el modelo optimizado de 1B parámetros
    return modelo_emb, llm

# Los modelos se instancian antes de interactuar con la interfaz
modelo_emb, llm = cargar_modelos_base()


# --- 2. BARRA LATERAL: CONTROL DE ARCHIVOS ---
with st.sidebar:
    st.header("📂 Tus Documentos")
    archivo_subido = st.file_uploader("Arrastra aquí un PDF", type="pdf")
    st.markdown("---")
    st.info("Sube un archivo para que la IA lo lea y aprenda su contenido.")

st.title("📚 Asistente de Lectura Universal")


# --- 3. EL MOTOR DE APRENDIZAJE EN VIVO (Optimizado) ---
# Pasamos el modelo_emb ya cargado como argumento para no volverlo a instanciar
@st.cache_resource(show_spinner=False)
def procesar_nuevo_documento(archivo, _modelo_emb):
    with st.spinner("🧠 Leyendo y memorizando el documento... (Esto tomará muy pocos segundos)"):
        # A. Archivo temporal
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as temp_file:
            temp_file.write(archivo.read())
            ruta_temporal = temp_file.name

        # B. Tubería clásica: Ingesta y Chunking (Tamaños moderados para velocidad)
        loader = PyPDFLoader(ruta_temporal)
        documento = loader.load()
        splitter = RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=100)
        fragmentos = splitter.split_documents(documento)

        # C. Creación instantánea de la BD vectorial usando el modelo en memoria RAM
        bd_dinamica = Chroma.from_documents(fragmentos, _modelo_emb)
        buscador = bd_dinamica.as_retriever(search_kwargs={"k": 4}) # k=3 reduce el texto inyectado
        
        # Limpieza
        os.remove(ruta_temporal)
        return buscador


# --- 4. LÓGICA DE LA INTERFAZ CENTRAL ---
if archivo_subido is None:
    st.warning("👈 Por favor, sube un documento PDF en el menú izquierdo para comenzar la charla.")
    st.session_state.mensajes = [] 

else:
    # Se le pasa el modelo_emb pre-calentado
    buscador = procesar_nuevo_documento(archivo_subido, modelo_emb)
    
    st.success(f"¡Documento '{archivo_subido.name}' asimilado! Hazme cualquier pregunta.")

    # Inicialización de la memoria
    if "mensajes" not in st.session_state:
        st.session_state.mensajes = []

    # Renderizar el historial visual en pantalla
    for mensaje in st.session_state.mensajes:
        with st.chat_message(mensaje["rol"]):
            st.markdown(mensaje["contenido"])

    pregunta = st.chat_input("Escribe tu pregunta...")

    if pregunta:
        st.session_state.mensajes.append({"rol": "user", "contenido": pregunta})
        with st.chat_message("user"):
            st.markdown(pregunta)

        # RAG Avanzado con Streaming continuo
        historial = "\n".join([f"{m['rol']}: {m['contenido']}" for m in st.session_state.mensajes[-4:]])
        docs_encontrados = buscador.invoke(pregunta)
        contexto = "\n\n".join(d.page_content for d in docs_encontrados)
        
        print("--- Radiografía del contexto ---")
        print(contexto)

        plantilla = f"""Eres un experto analista de documentos.
        Responde basándote ÚNICAMENTE en el Contexto provisto. 
        Si tienes la información total o general sobre lo que se pregunta, bríndala.
        Solo di "No tengo esa información" si el tema no se menciona en lo absoluto en el documento.
        
        Contexto: {contexto}
        Historial: {historial}
        Pregunta: {pregunta}
        Respuesta:"""

        with st.chat_message("assistant"):
            generador_respuesta = llm.stream(plantilla)
            respuesta = st.write_stream(generador_respuesta)
                
        st.session_state.mensajes.append({"rol": "assistant", "contenido": respuesta})