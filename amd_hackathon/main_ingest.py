# main_ingest.py
import uuid
from config import PDF_FILE_PATH

from chunker import run_text_chunking
from img_extractor import extract_images_with_context, link_images_to_chunks
from context_prefix import add_contextual_prefix
from indexing import build_text_index, build_image_index

def run_pipeline():
    print("🚀 Running Separated Ingestion Architecture...")

    # Phase 1: Text Layout Harvesting
    parent_child_chunks = run_text_chunking(PDF_FILE_PATH)

    # Phase 2: Graphic Harvesting (from img_extractor.py)
    image_chunks = extract_images_with_context(PDF_FILE_PATH)

    # Phase 3: Spatial Context Mapping (from img_extractor.py)
    parent_child_chunks = link_images_to_chunks(parent_child_chunks, image_chunks)

    # Phase 4: Tree Flattening & Prefix Conditioning
    for parent in parent_child_chunks:
        parent["id"] = parent.get("id", str(uuid.uuid4()))
        for child in parent["children"]:
            child["id"] = child.get("id", str(uuid.uuid4()))
            child["metadata"]["parent_id"] = parent["id"]

    parents_dict = {p["id"]: p for p in parent_child_chunks}
    children_flat = [c for p in parent_child_chunks for c in p["children"]]
    children_contextualized = add_contextual_prefix(children_flat, parents_dict)

    # Phase 5: DB Compilation and Packaging (from indexing.py)
    build_text_index(children_contextualized, parents_dict)
    build_image_index(image_chunks)

    print("\n🎉 All separate pipelines executed successfully and synchronized!")

if __name__ == "__main__":
    run_pipeline()