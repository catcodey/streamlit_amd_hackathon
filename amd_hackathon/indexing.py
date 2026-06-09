# indexing.py
import re
import faiss
import pickle
import numpy as np
from rank_bm25 import BM25Okapi
from config import STORE_DIR, embedding_model

def embed_texts(texts, batch_size=100):
    """Core text embedding utility function."""
    all_embeddings = []
    for i in range(0, len(texts), batch_size):
        batch = [t.strip() or "empty" for t in texts[i:i+batch_size]]
        embeddings = embedding_model.embed_documents(batch)
        all_embeddings.extend(embeddings)
        print(f"  Embedded {min(i+batch_size, len(texts))}/{len(texts)}")
    return all_embeddings

def tokenize(text):
    """Core tokenizer utility function for BM25 sparse logic."""
    return re.findall(r'[a-z0-9]+', text.lower())


def build_text_index(children_contextualized, parents_dict):
    """Generates Hybrid Dense (FAISS) + Sparse (BM25) indexes for text data."""
    print("\n--- Compiling Text Indices ---")
    texts = [c["content"] for c in children_contextualized]
    embeddings = embed_texts(texts)

    # 1. FAISS
    dim = len(embeddings[0])
    index = faiss.IndexFlatIP(dim)
    vectors = np.array(embeddings, dtype="float32")
    faiss.normalize_L2(vectors)
    index.add(vectors)
    faiss.write_index(index, f"{STORE_DIR}/faiss_index")
    print(f"✓ Saved FAISS text vector database")

    # 2. BM25
    tokenized = [tokenize(t) for t in texts]
    bm25 = BM25Okapi(tokenized)
    with open(f"{STORE_DIR}/bm25_index.pkl", "wb") as f:
        pickle.dump(bm25, f)
    print(f"✓ Saved BM25 sparse index")

    # 3. Structural Docstore
    docstore = {
        "children": {c["id"]: c for c in children_contextualized},
        "parents": parents_dict,
        "ordered_child_ids": [c["id"] for c in children_contextualized],
        "ordered_child_texts": texts,
    }
    with open(f"{STORE_DIR}/docstore.pkl", "wb") as f:
        pickle.dump(docstore, f)
    print(f"✓ Saved unified Docstore wrapper mappings")


def build_image_index(image_chunks):
    """Generates a contextual FAISS index specifically targeting graphical assets."""
    print("\n--- Compiling Image Context Indices ---")
    valid = [img for img in image_chunks if img.get("surrounding_context", "").strip()]
    if not valid:
        print("⚠ No valid image environments to parse.")
        return

    texts = [img["surrounding_context"] for img in valid]
    embeddings = embed_texts(texts)

    # 1. Image FAISS
    dim = len(embeddings[0])
    img_index = faiss.IndexFlatIP(dim)
    vectors = np.array(embeddings, dtype="float32")
    faiss.normalize_L2(vectors)
    img_index.add(vectors)
    faiss.write_index(img_index, f"{STORE_DIR}/image_faiss_index")
    print(f"✓ Saved FAISS image-context vector database")

    # 2. Image Store Metadata Object
    image_store = {
        "ordered_image_ids": [img["id"] for img in valid],
        "images": {
            img["id"]: {
                "id": img["id"],
                "image_path": img["image_path"],
                "surrounding_context": img["surrounding_context"],
                "nearest_heading": img["nearest_heading"],
                "metadata": img["metadata"],
            }
            for img in valid
        }
    }
    with open(f"{STORE_DIR}/image_store.pkl", "wb") as f:
        pickle.dump(image_store, f)
    print(f"✓ Saved image metadata document store")