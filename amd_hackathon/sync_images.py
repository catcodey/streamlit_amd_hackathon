# sync_images.py
import pickle
import os
from config import STORE_DIR

def append_images_to_chunks():
    docstore_path = os.path.join(STORE_DIR, "docstore.pkl")
    img_store_path = os.path.join(STORE_DIR, "image_store.pkl")

    if not os.path.exists(docstore_path) or not os.path.exists(img_store_path):
        print("❌ Missing database files. Run main_ingest.py first.")
        return

    # Load data
    with open(docstore_path, "rb") as f:
        docstore = pickle.load(f)
    with open(img_store_path, "rb") as f:
        img_store = pickle.load(f)

    children = docstore.get("children", {})
    images = img_store.get("images", {})

    print(f"🔄 Syncing {len(images)} images to child chunks...")

    # Match images to child chunks based on shared metadata headings or page numbers
    updated_count = 0
    for img_id, img_data in images.items():
        img_heading = img_data.get("nearest_heading", "").lower().strip()
        img_path = img_data.get("image_path")
        img_page = img_data.get("page_num")

        for cid, child_data in children.items():
            child_metadata = child_data.get("metadata", {})
            # Look directly inside the actual text of the chunk
            chunk_content = child_data.get("content", "").lower()
            
            # Extract individual keywords from the image heading text
            # Cleans up newlines and splits strings like '9k, 12k' into distinct terms
            img_terms = [t.strip() for t in img_heading.replace('\n', ' ').split(',') if len(t.strip()) > 1]
            
            # Match condition: If the text chunk mentions key phrases from the image heading
            content_match = any(term in chunk_content for term in img_terms if term not in ['top view', 'app'])

            if content_match:
                if "image_paths" not in child_metadata:
                    child_metadata["image_paths"] = []
                if img_path not in child_metadata["image_paths"]:
                    child_metadata["image_paths"].append(img_path)
                    updated_count += 1

    # Save changes back to docstore.pkl
    with open(docstore_path, "wb") as f:
        pickle.dump(docstore, f)

    print(f"✅ Successfully linked images across {updated_count} text chunks!")

if __name__ == "__main__":
    append_images_to_chunks()