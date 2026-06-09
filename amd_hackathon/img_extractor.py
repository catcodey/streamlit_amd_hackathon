# img_extractor.py
import fitz
import uuid
from pathlib import Path
from config import IMAGE_OUTPUT_DIR

def extract_images_with_context(pdf_path: str, min_size: int = 100):
    """Extracts images from PDF and parses immediate surrounding text layout."""
    doc = fitz.open(pdf_path)
    image_chunks = []

    for page_num, page in enumerate(doc, start=1):
        blocks = page.get_text("blocks")
        text_blocks = sorted(
            [(b[1], b[4].strip()) for b in blocks if b[6] == 0 and b[4].strip()],
            key=lambda x: x[0]
        )

        for img_index, img in enumerate(page.get_images(full=True)):
            xref = img[0]
            base_image = doc.extract_image(xref)
            w, h = base_image["width"], base_image["height"]

            if w < min_size or h < min_size:
                continue

            img_bbox = page.get_image_rects(xref)
            img_y = img_bbox[0].y0 if img_bbox else None

            above_blocks = []
            below_blocks = []

            if img_y is not None:
                above_blocks = [t for (y, t) in text_blocks if y < img_y][-2:]
                below_blocks = [t for (y, t) in text_blocks if y > img_y][:1]
            else:
                all_texts = [t for (_, t) in text_blocks]
                above_blocks = all_texts[:2]

            nearest_heading = ""
            for t in reversed(above_blocks):
                if len(t.split()) <= 10:
                    nearest_heading = t
                    break

            surrounding_context = " | ".join(filter(None, [
                nearest_heading,
                " ".join(above_blocks),
                " ".join(below_blocks)
            ]))

            img_bytes = base_image["image"]
            ext = base_image["ext"]
            img_id = str(uuid.uuid4())[:8]
            img_filename = f"page{page_num}_img{img_index}_{img_id}.{ext}"
            img_path = f"{IMAGE_OUTPUT_DIR}/{img_filename}"

            with open(img_path, "wb") as f:
                f.write(img_bytes)

            image_chunks.append({
                "id": img_id,
                "image_path": img_path,
                "nearest_heading": nearest_heading,
                "surrounding_context": surrounding_context,
                "metadata": {
                    "page": page_num,
                    "source": pdf_path,
                    "chunk_type": "image",
                    "width": w,
                    "height": h,
                }
            })

    print(f"✓ Extracted {len(image_chunks)} images via PyMuPDF")
    return image_chunks


def link_images_to_chunks(parent_child_chunks, image_chunks):
    """Links image asset identifiers to matching text chunk hierarchies."""
    for parent in parent_child_chunks:
        parent_page = parent["metadata"].get("page")
        parent_section = parent["metadata"].get("section_path", "").lower()
        linked_image_ids = []

        for img in image_chunks:
            img_page = img["metadata"]["page"]
            img_heading = img["nearest_heading"].lower()

            if img_page != parent_page:
                continue

            if parent_section and img_heading:
                overlap = any(
                    word in img_heading
                    for word in parent_section.split()
                    if len(word) > 3
                )
                if overlap:
                    linked_image_ids.append(img["id"])
            else:
                linked_image_ids.append(img["id"])

        parent["metadata"]["image_ids"] = linked_image_ids

        for child in parent["children"]:
            child["metadata"]["image_ids"] = linked_image_ids

    print(f"✓ Images dynamically mapped to parent-child contexts")
    return parent_child_chunks