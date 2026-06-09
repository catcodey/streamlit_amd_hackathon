import pdfplumber
import fitz
import os
import json
import uuid

PDF_PATH = "/Users/bbhavna/Desktop/rag_hackathon/testing_2.pdf"
IMG_DIR = "images"
TABLES_OUTPUT_JSON = "tables_store.json"

os.makedirs(IMG_DIR, exist_ok=True)
THRESHOLD = 80

def bbox_distance(a, b):
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b

    dx = max(bx0 - ax1, ax0 - bx1, 0)
    dy = max(by0 - ay1, ay0 - by1, 0)

    return (dx**2 + dy**2) ** 0.5

# Step 1: Extract all tables using pdfplumber
tables_data = {}
with pdfplumber.open(PDF_PATH) as pdf:
    for p_idx, page in enumerate(pdf.pages):
        tables = page.find_tables()
        # Keep track of structural rows and bounding boxes
        tables_data[p_idx] = [(t.bbox, t.extract()) for t in tables]

# Step 2: Extract images using PyMuPDF (fitz)
doc = fitz.open(PDF_PATH)
images_data = {}

for p_idx, page in enumerate(doc):
    imgs = []
    for img_index, img in enumerate(page.get_images(full=True)):
        xref = img[0]
        pix = fitz.Pixmap(doc, xref)

        # Retain the exact file system path used by your main chunking pipeline
        img_filename = f"page{p_idx + 1}_img{img_index}.png"  
        img_path = f"{IMG_DIR}/{img_filename}"
        pix.save(img_path)

        rects = page.get_image_rects(xref)
        for r in rects:
            imgs.append((img_path, (r.x0, r.y0, r.x1, r.y1)))

    images_data[p_idx] = imgs

# Step 3: Match and build the Structured JSON Store
structured_tables_store = []

for page_idx in tables_data:
    page_num = page_idx + 1  # Standardize to 1-based indexing
    tables = tables_data[page_idx]
    images = images_data.get(page_idx, [])

    for t_idx, (t_bbox, table_content) in enumerate(tables):
        # Skip empty extractions
        if not table_content or not any(any(cell for cell in row) for row in table_content):
            continue
            
        matched_image_path = None
        
        # Check boundary distances to find close images
        for img_path, i_bbox in images:
            if bbox_distance(t_bbox, i_bbox) < THRESHOLD:
                matched_image_path = img_path
                break  # Linked combination found

        # Generate text representations of table content for semantic searching
        table_text_representation = " | ".join([
            " ".join([str(cell) for cell in row if cell]) 
            for row in table_content
        ])

        # Formulate a clean, isolated database entry
        table_entry = {
            "table_id": f"table_{uuid.uuid4().hex[:8]}",
            "page": page_num,
            "linked_image_path": matched_image_path,  # String or None (Standalone)
            "headers": table_content[0] if len(table_content) > 0 else [],
            "data": table_content,
            "searchable_text": table_text_representation
        }
        
        structured_tables_store.append(table_entry)

# Step 4: Write out the centralized table records database
with open(TABLES_OUTPUT_JSON, "w") as f:
    json.dump(structured_tables_store, f, indent=4)

print(f"✓ Processed {len(structured_tables_store)} total tables.")
print(f"✓ Saved master database to: {TABLES_OUTPUT_JSON}")