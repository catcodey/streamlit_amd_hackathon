"""Orchestrates document ingestion using existing pipeline modules (unchanged structure)."""

import os
import shutil
import uuid

from config import PDF_FILE_PATH, UPLOAD_DIR

from chunker import run_text_chunking
from img_extractor import extract_images_with_context, link_images_to_chunks
from context_prefix import add_contextual_prefix
from indexing import build_text_index, build_image_index


def run_ingest_pipeline(pdf_path: str | None = None) -> dict:
    """
    Full ingest: chunk → extract images → link → embed → index.
    Also refreshes tables_store.json via sync_tables (expects PDF at config path).
    """
    pdf_path = pdf_path or PDF_FILE_PATH
    if not os.path.exists(pdf_path):
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    # sync_tables.py uses a fixed PDF_PATH; copy so tables/images stay aligned
    if os.path.abspath(pdf_path) != os.path.abspath(PDF_FILE_PATH):
        shutil.copy2(pdf_path, PDF_FILE_PATH)
        pdf_path = PDF_FILE_PATH

    print("🚀 Running ingest pipeline...")

    parent_child_chunks = run_text_chunking(pdf_path)
    image_chunks = extract_images_with_context(pdf_path)
    parent_child_chunks = link_images_to_chunks(parent_child_chunks, image_chunks)

    for parent in parent_child_chunks:
        parent["id"] = parent.get("id", str(uuid.uuid4()))
        for child in parent["children"]:
            child["id"] = child.get("id", str(uuid.uuid4()))
            child["metadata"]["parent_id"] = parent["id"]

    parents_dict = {p["id"]: p for p in parent_child_chunks}
    children_flat = [c for p in parent_child_chunks for c in p["children"]]
    children_contextualized = add_contextual_prefix(children_flat, parents_dict)

    build_text_index(children_contextualized, parents_dict)
    build_image_index(image_chunks)

    # Existing sync scripts (unchanged) — tables → tables_store.json, images → images/
    import subprocess
    import sys

    script_dir = os.path.dirname(os.path.abspath(__file__))
    subprocess.run(
        [sys.executable, "sync_tables.py"],
        check=True,
        cwd=script_dir,
    )
    from sync_images import append_images_to_chunks

    append_images_to_chunks()

    return {
        "status": "success",
        "pdf": pdf_path,
        "parents": len(parent_child_chunks),
        "children": len(children_flat),
        "images": len(image_chunks),
    }


def save_uploaded_pdf(file_bytes: bytes, filename: str) -> str:
    """Persist an uploaded PDF and return its path."""
    os.makedirs(UPLOAD_DIR, exist_ok=True)
    safe_name = os.path.basename(filename) or "upload.pdf"
    dest = os.path.join(UPLOAD_DIR, safe_name)
    with open(dest, "wb") as f:
        f.write(file_bytes)
    return dest
