from config import PDF_FILE_PATH, PARENT_MAX_CHARS, CHILD_MAX_CHARS

import re
import uuid
from collections import defaultdict
from unstructured.partition.pdf import partition_pdf

# ---------------- CONFIG ----------------
PARENT_MAX_CHARS = 1500
CHILD_MAX_CHARS = 400

pdf_file_path = "testing_2.pdf"

# ---------------- IMAGE STORAGE ----------------
page_images = defaultdict(list)

# ---------------- HELPERS ----------------
def is_main_section(item):
    return item["type"] == "Title" and bool(re.match(r'^\d+\.\s', item["text"].strip()))

def is_subsection(item):
    return item["type"] == "Title" and bool(re.match(r'^\d+\.\d+', item["text"].strip()))

def is_warning(item):
    return bool(re.search(r'\b(WARNING|CAUTION|DANGER|NOTE)\b', item["text"], re.IGNORECASE))

def is_noise(item):
    text = item["text"].strip()
    return item["type"] == "UncategorizedText" and (
        re.match(r'^[\d\s\|\-]+$', text) or len(text) < 4
    )

def split_into_children(text):
    sentences = re.split(r'(?<=[.!?])\s+', text)
    chunks, cur, length = [], [], 0

    for s in sentences:
        if length + len(s) > CHILD_MAX_CHARS and cur:
            chunks.append(" ".join(cur))
            cur = [s]
            length = len(s)
        else:
            cur.append(s)
            length += len(s)

    if cur:
        chunks.append(" ".join(cur))

    return chunks

# ---------------- MAIN CHUNKER ----------------
def create_parent_child_chunks(data):
    parents = []
    current_content = []
    current_section = "General"
    current_subsection = ""
    current_page = None
    current_type = "body"

    def flush_parent():
        nonlocal current_content, current_page

        if not current_content:
            return

        full_text = "\n".join(current_content)

        section_path = current_section
        if current_subsection:
            section_path = f"{current_section} > {current_subsection}"

        # ✅ attach images cleanly (NO text injection)
        images = page_images.get(current_page, [])

        parent = {
            "id": str(uuid.uuid4()),
            "content": full_text,
            "metadata": {
                "section_path": section_path,
                "page": current_page,
                "chunk_type": current_type,
                "images": images
            },
            "children": []
        }

        # children
        for child_text in split_into_children(full_text):
            parent["children"].append({
                "id": str(uuid.uuid4()),
                "content": child_text,
                "metadata": {
                    "section_path": section_path,
                    "page": current_page,
                    "images": images
                }
            })

        parents.append(parent)
        current_content = []

    # ---------------- LOOP ----------------
    for item in data:

        text = item["text"].strip()
        page = item["metadata"].get("page_number")

        # ✅ IMAGE HANDLING (FIXED)
        if item["type"] == "Image":
            page_images[page].append({
                "page": page,
                "type": "image"
            })
            continue

        if is_noise(item) or not text:
            continue

        # section handling
        if is_main_section(item):
            flush_parent()
            current_section = text
            current_subsection = ""
            current_page = page
            current_type = "section"
            continue

        if is_subsection(item):
            flush_parent()
            current_subsection = text
            current_page = page
            current_type = "section"
            continue

        current_page = current_page or page
        current_content.append(text)

    flush_parent()
    return parents

# ---------------- RUN ----------------



def run_text_chunking(pdf_path=PDF_FILE_PATH):
    """Parses PDF text layouts and builds parent-child trees."""
    elements = partition_pdf(
        filename=pdf_path,
        infer_table_structure=True,
        languages=["eng"],
        strategy="hi_res"
    )
    
    data_for_chunks = [
        {
            "text": el.text,
            "type": el.category,
            "metadata": el.metadata.to_dict()
        }
        for el in elements
    ]
    
    parent_child_chunks = create_parent_child_chunks(data_for_chunks)
    return parent_child_chunks


