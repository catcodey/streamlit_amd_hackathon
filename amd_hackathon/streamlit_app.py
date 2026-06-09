import os
import shutil
import uuid
from pathlib import Path
import streamlit as st
import io
import time
import numpy as np

# --- ENVIRONMENT INITIALIZATION ---
_root = Path(__file__).resolve().parent.parent
from dotenv import load_dotenv
load_dotenv(_root / ".env")
load_dotenv(Path(__file__).resolve().parent / ".env", override=True)

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

# Directory setups
os.makedirs("static", exist_ok=True)
os.makedirs("images", exist_ok=True)
os.makedirs("store/images", exist_ok=True)
os.makedirs("uploads", exist_ok=True)

# Direct Backend Module Imports
from ingest_service import run_ingest_pipeline, save_uploaded_pdf
from retriever import RAGEngine
from speech import transcribe_audio

# Import microphone tracking utilities
import sounddevice as sd
import scipy.io.wavfile as wav

# --- PERSIST BACKEND STATE IN STREAMLIT ---
if "rag" not in st.session_state:
    st.session_state.rag = RAGEngine()

if "is_recording" not in st.session_state:
    st.session_state.is_recording = False

st.set_page_config(page_title="Field Service AI", layout="wide")

# --- SIDEBAR: INGEST, VISION, STATUS ---
st.sidebar.title("Field Service AI")
st.sidebar.caption("Manual intelligence · Vision · Voice · Chat")

st.sidebar.header("1 · Ingest Manual")
pdf_file = st.sidebar.file_uploader("Upload PDF manual", type=["pdf"]) 
if pdf_file is not None:
    if st.sidebar.button("Ingest & Index"):
        with st.spinner("Uploading and ingesting (may take several minutes)…"):
            try:
                content = pdf_file.getvalue()
                pdf_path = save_uploaded_pdf(content, pdf_file.name)
                result = run_ingest_pipeline(pdf_path)
                
                st.session_state.rag = RAGEngine()
                st.sidebar.success("Ingest complete")
            except Exception as e:
                st.sidebar.error(str(e))

st.sidebar.header("2 · Field Photo")
photo_file = st.sidebar.file_uploader("Upload field photo", type=["jpg","jpeg","png","webp"]) 
vision_submit = st.sidebar.button("Analyze Photo")

# --- MAIN INTERFACE LAYOUT ---
st.header("Technician Chat")

if "chat_history" not in st.session_state:
    st.session_state.chat_history = [("ai", "Hello! Upload your service manual, then ask troubleshooting questions or scan equipment with your camera.")]

col1, col2 = st.columns([2, 1])

# --- LEFT COLUMN: CHAT INTERACTION & CONTROLS ---
with col1:
    # Historic conversation logs
    for role, text in st.session_state.chat_history:
        if role == "user":
            st.markdown(f"**User:** {text}")
        else:
            st.markdown(f"**Assistant:** {text}")

    st.markdown("---")

    # 1. Unified Text Input Segment
    query = st.text_input("Ask about procedures, wiring, fault codes…", key="query_input")
    if st.button("Send Text Message", use_container_width=True):
        if query.strip():
            st.session_state.chat_history.append(("user", query.strip()))
            with st.spinner("Searching manual…"):
                try:
                    answer, images, tables, expanded_query, follow_ups = st.session_state.rag.generate_answer(query.strip())
                    st.session_state.chat_history.append(("ai", answer))
                    st.session_state["last_images"] = images
                    st.session_state["last_tables"] = tables 
                    st.session_state["last_expanded_query"] = expanded_query
                    st.session_state["last_follow_ups"] = follow_ups
                except Exception as e:
                    st.session_state.chat_history.append(("ai", f"Error: {e}"))
            st.rerun()

    # 2. Native Microphone Voice Console
    # 2. Hardware Microphone Control (Directly using your working sounddevice parameters)
    st.write("")
    import sounddevice as sd
    import scipy.io.wavfile as wav

    if st.button("🎙️ Record & Send Voice (30 Sec Max)", use_container_width=True):
        # We use a fixed duration here just like your capture_and_transcribe_local function
        duration = 10.0
        sample_rate = 16000
        
        with st.spinner("🎙️ Listening... Speak into your microphone now."):
            try:
                # 1. Run your exact working audio capture array layout
                audio = sd.rec(int(sample_rate * duration), samplerate=sample_rate, channels=1, dtype='float32')
                
                # Show a visual countdown tracker while recording
                progress_bar = st.progress(0)
                for percent_complete in range(100):
                    time.sleep(duration / 100)
                    progress_bar.progress(percent_complete + 1)
                sd.wait()
                
                # 2. Convert float32 -> int16 exactly as your code expects
                audio_to_write = (audio * 32767).astype(np.int16)
                if audio_to_write.ndim > 1 and audio_to_write.shape[1] == 1:
                    audio_to_write = audio_to_write.reshape((-1,))

                # 3. Dump the array directly into memory bytes
                buffer = io.BytesIO()
                wav.write(buffer, sample_rate, audio_to_write)
                wav_bytes = buffer.getvalue()

                # 4. Hand off to your stable transcribe_audio code
                with st.spinner("🔄 Transcribing with Whisper..."):
                    result = transcribe_audio(wav_bytes, "live_mic.wav")
                    transcript = result["transcript"]
                
                if transcript.strip():
                    st.session_state.chat_history.append(("user", f"🎤 {transcript}"))
                    
                    # 5. Run the RAG generation pipeline
                    answer, images, tables, expanded_query, follow_ups = st.session_state.rag.generate_answer(transcript)
                    st.session_state.chat_history.append(("ai", answer))
                    st.session_state["last_images"] = images
                    st.session_state["last_tables"] = tables
                    st.session_state["last_expanded_query"] = expanded_query
                    st.session_state["last_follow_ups"] = follow_ups
                else:
                    st.warning("No audio text could be parsed. Check your mic input levels.")
                    
            except Exception as e:
                st.session_state.chat_history.append(("ai", f"Voice audio conversion error: {e}"))
        st.rerun()

    # 3. Query Optimizations & Instant Action Suggestions
    if "last_expanded_query" in st.session_state and st.session_state["last_expanded_query"]:
        st.caption(f"🔍 **Expanded Query:** {st.session_state['last_expanded_query']}")

    if "last_follow_ups" in st.session_state and st.session_state["last_follow_ups"]:
        st.markdown("### Suggested Follow-ups")
        for idx, suggestion in enumerate(st.session_state["last_follow_ups"]):
            if st.button(f"👉 {suggestion}", key=f"btn_{abs(hash(suggestion))}_{idx}", use_container_width=True):
                st.session_state.chat_history.append(("user", suggestion))
                with st.spinner("Searching manual…"):
                    answer, images, tables, expanded_query, follow_ups = st.session_state.rag.generate_answer(suggestion)
                    st.session_state.chat_history.append(("ai", answer))
                    st.session_state["last_images"] = images
                    st.session_state["last_tables"] = tables 
                    st.session_state["last_expanded_query"] = expanded_query
                    st.session_state["last_follow_ups"] = follow_ups
                st.rerun()

# --- RIGHT COLUMN: CONTEXTUAL MEDIA & VISION PANEL ---
with col2:
    st.subheader("Contextual Media")
    vision_summary = st.empty()
    image_view = st.empty()

    if "last_images" in st.session_state and st.session_state["last_images"]:
        st.markdown("### Relevant Diagrams")
        for src in st.session_state["last_images"]:
            clean_path = src.lstrip("/")
            if os.path.exists(clean_path):
                st.image(clean_path, use_container_width=True)

    if "last_tables" in st.session_state and st.session_state["last_tables"]:
        st.markdown("### Relevant Reference Data")
        import pandas as pd
        
        for table in st.session_state["last_tables"]:
            try:
                if isinstance(table, dict) and "headers" in table and "data" in table:
                    headers = table["headers"]
                    data_rows = table["data"]
                    
                    if data_rows and data_rows[0] == headers:
                        data_rows = data_rows[1:]
                    
                    unique_headers = []
                    counts = {}
                    for h in headers:
                        if h in counts:
                            counts[h] += 1
                            unique_headers.append(f"{h}_{counts[h]}")
                        else:
                            counts[h] = 0
                            unique_headers.append(h)
                    
                    df = pd.DataFrame(data_rows, columns=unique_headers)
                    st.dataframe(df, use_container_width=True)
                else:
                    st.write(table)
            except Exception as e:
                st.error(f"Error parsing table columns: {e}")

# Handle standalone field vision loops (Updated to display uploaded image)
if vision_submit and photo_file is not None:
    with st.spinner("Analyzing photo…"):
        try:
            ext = os.path.splitext(photo_file.name)[1] or ".jpg"
            save_name = f"field_{uuid.uuid4().hex[:8]}{ext}"
            save_path = os.path.join("uploads", save_name)
            with open(save_path, "wb") as f:
                f.write(photo_file.getvalue())

            # 1. Execute your exact RAG image pipeline block
            data = st.session_state.rag.answer_from_image(save_path)
            
            # Extract fields mimicking your working API JSON response structure
            v = data.get("vision_analysis", {})
            structured_summary = f"📋 **Equipment:** {v.get('equipment_type','—')} | **Labels:** {v.get('visible_labels','—')} | **Condition:** {v.get('condition_notes','—')}"
            main_answer = data.get("answer", "")
            
            # 2. Append directly to active conversation history logs
            st.session_state.chat_history.append(("user", f"📸 Sent a field snapshot ({photo_file.name})"))
            st.session_state.chat_history.append(("ai", f"{structured_summary}\n\n{main_answer}"))
            
            # 3. Handle context media state *and* include the uploaded photo
            found_diagrams = data.get('images', [])
            
            # 👉 ADD THIS: Inject the saved path of the field photo itself as the first item
            # We add a leading '/' to make sure the st.image handler in col2 finds it.
            context_images = [save_path] + found_diagrams
            
            # Pass the updated list to session state
            st.session_state["last_images"] = context_images
            st.session_state["last_tables"] = data.get('tables', [])
            st.session_state["last_expanded_query"] = data.get('expanded_query', '')
            st.session_state["last_follow_ups"] = data.get('follow_up_queries', [])
            
        except Exception as e:
            st.error(f"Vision processing loop error: {e}")
        st.rerun()

# --- SIDEBAR STATUS MONITOR ---
st.sidebar.markdown("---")
if st.session_state.rag.is_ready:
    st.sidebar.success(f"Indexed · {len(st.session_state.rag.child_ids)} chunks · {len(st.session_state.rag.tables_db)} tables")
else:
    st.sidebar.warning("Not indexed — upload a PDF first")

# Log chat history backends
log_path = Path("chat_log.txt")
with log_path.open("a") as f:
    for role, text in st.session_state.chat_history[-2:]:
        f.write(f"[{role}] {text}\n")