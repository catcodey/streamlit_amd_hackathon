# # retriever.py
# import os

# os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
# import pickle
# import json
# import faiss
# import numpy as np
# import requests
# from rank_bm25 import BM25Okapi

# from config import STORE_DIR, OLLAMA_URL, TABLES_STORE_JSON
# from agents import expand_query, generate_follow_up_questions, generate_rag_answer


# def _normalize_image_url(path: str) -> str:
#     """Map stored paths to FastAPI static URLs."""
#     if not path:
#         return path
#     p = path.replace("\\", "/")
#     if p.startswith("http"):
#         return p
#     if p.startswith("/"):
#         return p
#     if p.startswith("store/images"):
#         return "/" + p
#     if p.startswith("images/"):
#         return "/" + p
#     return "/" + p.lstrip("./")


# class RAGEngine:
#     def __init__(self):
#         index_path = os.path.join(STORE_DIR, "faiss_index")
#         docstore_path = os.path.join(STORE_DIR, "docstore.pkl")

#         if not os.path.exists(index_path) or not os.path.exists(docstore_path):
#             self._ready = False
#             self.children = {}
#             self.child_ids = []
#             self.bm25 = None
#             self.text_index = None
#             self.tables_db = self._load_tables()
#             self.image_store = {}
#             return

#         self._ready = True
#         self.text_index = faiss.read_index(index_path)

#         with open(docstore_path, "rb") as f:
#             self.docstore = pickle.load(f)

#         self.children = self.docstore.get("children", {})
#         self.child_ids = list(self.children.keys())

#         corpus = [self.children[cid]["content"].lower().split() for cid in self.child_ids]
#         self.bm25 = BM25Okapi(corpus)

#         self.tables_db = self._load_tables()
#         self.image_store = self._load_image_store()

#     def _load_tables(self):
#         if os.path.exists(TABLES_STORE_JSON):
#             with open(TABLES_STORE_JSON, "r") as f:
#                 return json.load(f)
#         return []

#     def _load_image_store(self):
#         path = os.path.join(STORE_DIR, "image_store.pkl")
#         if os.path.exists(path):
#             with open(path, "rb") as f:
#                 return pickle.load(f).get("images", {})
#         return {}

#     @property
#     def is_ready(self) -> bool:
#         return self._ready

#     def get_embedding(self, text: str):
#         response = requests.post(
#             f"{OLLAMA_URL}/api/embeddings",
#             json={"model": "nomic-embed-text", "prompt": text},
#         )
#         response.raise_for_status()
#         return np.array(response.json()["embedding"], dtype=np.float32)

#     def _resolve_chunk_images(self, child: dict) -> list[str]:
#         paths = []
#         meta = child.get("metadata", {})

#         if "image_paths" in meta:
#             paths.extend(meta["image_paths"])

#         for img_id in meta.get("image_ids", []):
#             img = self.image_store.get(img_id)
#             if img and img.get("image_path"):
#                 paths.append(img["image_path"])

#         return paths

#     def _table_matches_query(self, table: dict, query: str) -> bool:
#         q_tokens = set(query.lower().split())
#         text = (table.get("searchable_text") or "").lower()
#         t_tokens = set(text.split())
#         return len(q_tokens & t_tokens) >= 2 or query.lower() in text

#     def hybrid_search(self, query: str, top_k: int = 4):
#         if not self._ready:
#             return "", [], []

#         query_vector = self.get_embedding(query).reshape(1, -1)
#         _, dense_indices = self.text_index.search(query_vector, top_k * 2)
#         dense_results = [self.child_ids[idx] for idx in dense_indices[0] if idx != -1]

#         tokenized_query = query.lower().split()
#         sparse_scores = self.bm25.get_scores(tokenized_query)
#         sparse_indices = np.argsort(sparse_scores)[::-1][:top_k * 2]
#         sparse_results = [self.child_ids[idx] for idx in sparse_indices]

#         rrf_scores = {}

#         def add_rrf(results):
#             for rank, cid in enumerate(results):
#                 rrf_scores[cid] = rrf_scores.get(cid, 0.0) + (1.0 / (60 + rank))

#         add_rrf(dense_results)
#         add_rrf(sparse_results)

#         sorted_cids = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)[:top_k]

#         context_chunks = []
#         image_paths = []
#         found_tables = []

#         for cid, _ in sorted_cids:
#             child = self.children[cid]
#             context_chunks.append(child["content"])

#             for img_path in self._resolve_chunk_images(child):
#                 image_paths.append(img_path)

#                 linked_table = next(
#                     (t for t in self.tables_db if t.get("linked_image_path") == img_path),
#                     None,
#                 )
#                 if linked_table and linked_table not in found_tables:
#                     found_tables.append(linked_table)

#         for img_path in list(set(image_paths)):
#             for t in self.tables_db:
#                 if t.get("linked_image_path") == img_path and t not in found_tables:
#                     found_tables.append(t)

#         for t in self.tables_db:
#             if t.get("linked_image_path") is None and self._table_matches_query(t, query):
#                 if t not in found_tables:
#                     found_tables.append(t)

#         for t in found_tables:
#             lip = t.get("linked_image_path")
#             if lip:
#                 image_paths.append(lip)

#         urls = [_normalize_image_url(p) for p in set(image_paths) if p]
#         return "\n\n".join(context_chunks), urls, found_tables

#     def _format_table_context(self, tables: list) -> str:
#         if not tables:
#             return ""
#         parts = ["\nStructured Table Data Context:"]
#         for t in tables:
#             parts.append(f"[Table from Page {t.get('page', '?')}]")
#             for row in t.get("data", []):
#                 parts.append(
#                     " | ".join([str(cell) if cell is not None else "" for cell in row])
#                 )
#         return "\n".join(parts)

#     def generate_answer(self, query: str, use_expansion: bool = True):
#         if not self._ready:
#             return (
#                 "Knowledge base not indexed yet. Upload a PDF manual using the ingest panel first.",
#                 [],
#                 [],
#                 query,
#                 [],
#             )

#         search_query = expand_query(query) if use_expansion else query
#         context, images, tables = self.hybrid_search(search_query)
#         table_context = self._format_table_context(tables)

#         answer = generate_rag_answer(
#             question=query,
#             context=context,
#             table_context=table_context,
#         )
#         follow_ups = generate_follow_up_questions(query, answer)
#         return answer, images, tables, search_query, follow_ups

#     def answer_from_speech(self, audio_path: str = None):
#         """Directly uses the streamlined recording script to query the RAG index."""
#         from amd_hackathon.speech import capture_and_transcribe_local

#         # Triggers your exact recording/transcription block
#         transcript = capture_and_transcribe_local(duration=10)
        
#         if not transcript or len(transcript.strip()) < 2:
#             return {
#                 "transcript": "",
#                 "answer": "No speech detected. Please speak clearly.",
#                 "images": [],
#                 "tables": [],
#                 "expanded_query": "",
#                 "follow_up_queries": [],
#             }

#         # Query the vector DB index directly with the raw transcript text
#         answer, images, tables, expanded_query, follow_ups = self.generate_answer(
#             transcript, use_expansion=True
#         )

#         return {
#             "transcript": transcript,
#             "clean_query": transcript,
#             "answer": answer,
#             "images": images,
#             "tables": tables,
#             "expanded_query": expanded_query,
#             "follow_up_queries": follow_ups,
#         }

        
#     def answer_from_image(self, image_path: str):
#         from agents import analyze_field_image

#         analysis = analyze_field_image(image_path)
#         search_query = analysis.search_query
#         answer, images, tables, _, _ = self.generate_answer(
#             search_query, use_expansion=False
#         )
#         display_question = (
#             f"Field photo — {analysis.equipment_type}. "
#             f"Labels: {analysis.visible_labels}. "
#             f"Condition: {analysis.condition_notes}"
#         ).strip()
#         follow_ups = generate_follow_up_questions(display_question, answer)
#         return {
#             "answer": answer,
#             "images": images,
#             "tables": tables,
#             "search_query": search_query,
#             "vision_analysis": analysis.model_dump(),
#             "follow_up_queries": follow_ups,
#         }

# retriever.py
import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import pickle
import json
import faiss
import numpy as np
import requests
from rank_bm25 import BM25Okapi

from config import STORE_DIR, OLLAMA_URL, TABLES_STORE_JSON
from agents import expand_query, generate_follow_up_questions, generate_rag_answer


def _normalize_image_url(path: str) -> str:
    """Map stored paths to FastAPI static URLs."""
    if not path:
        return path
    p = path.replace("\\", "/")
    if p.startswith("http"):
        return p
    if p.startswith("/"):
        return p
    if p.startswith("store/images"):
        return "/" + p
    if p.startswith("images/"):
        return "/" + p
    return "/" + p.lstrip("./")


class RAGEngine:
    def __init__(self):
        index_path = os.path.join(STORE_DIR, "faiss_index")
        docstore_path = os.path.join(STORE_DIR, "docstore.pkl")

        if not os.path.exists(index_path) or not os.path.exists(docstore_path):
            self._ready = False
            self.children = {}
            self.child_ids = []
            self.bm25 = None
            self.text_index = None
            self.tables_db = self._load_tables()
            self.image_store = {}
            return

        self._ready = True
        self.text_index = faiss.read_index(index_path)

        with open(docstore_path, "rb") as f:
            self.docstore = pickle.load(f)

        self.children = self.docstore.get("children", {})
        self.child_ids = list(self.children.keys())

        corpus = [self.children[cid]["content"].lower().split() for cid in self.child_ids]
        self.bm25 = BM25Okapi(corpus)

        self.tables_db = self._load_tables()
        self.image_store = self._load_image_store()

    def _load_tables(self):
        if os.path.exists(TABLES_STORE_JSON):
            with open(TABLES_STORE_JSON, "r") as f:
                return json.load(f)
        return []

    def _load_image_store(self):
        path = os.path.join(STORE_DIR, "image_store.pkl")
        if os.path.exists(path):
            with open(path, "rb") as f:
                return pickle.load(f).get("images", {})
        return {}

    @property
    def is_ready(self) -> bool:
        return self._ready

    def get_embedding(self, text: str):
        response = requests.post(
            f"{OLLAMA_URL}/api/embeddings",
            json={"model": "nomic-embed-text", "prompt": text},
        )
        response.raise_for_status()
        return np.array(response.json()["embedding"], dtype=np.float32)

    def _resolve_chunk_images(self, child: dict) -> list[str]:
        paths = []
        meta = child.get("metadata", {})

        if "image_paths" in meta:
            paths.extend(meta["image_paths"])

        for img_id in meta.get("image_ids", []):
            img = self.image_store.get(img_id)
            if img and img.get("image_path"):
                paths.append(img["image_path"])

        return paths

    def _table_matches_query(self, table: dict, query: str) -> bool:
        q_tokens = set(query.lower().split())
        text = (table.get("searchable_text") or "").lower()
        t_tokens = set(text.split())
        return len(q_tokens & t_tokens) >= 2 or query.lower() in text

    def hybrid_search(self, query: str, top_k: int = 4):
        if not self._ready:
            return "", [], []

        query_vector = self.get_embedding(query).reshape(1, -1)
        _, dense_indices = self.text_index.search(query_vector, top_k * 2)
        dense_results = [self.child_ids[idx] for idx in dense_indices[0] if idx != -1]

        tokenized_query = query.lower().split()
        sparse_scores = self.bm25.get_scores(tokenized_query)
        sparse_indices = np.argsort(sparse_scores)[::-1][:top_k * 2]
        sparse_results = [self.child_ids[idx] for idx in sparse_indices]

        rrf_scores = {}

        def add_rrf(results):
            for rank, cid in enumerate(results):
                rrf_scores[cid] = rrf_scores.get(cid, 0.0) + (1.0 / (60 + rank))

        add_rrf(dense_results)
        add_rrf(sparse_results)

        sorted_cids = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)[:top_k]

        context_chunks = []
        image_paths = []
        found_tables = []

        for cid, _ in sorted_cids:
            child = self.children[cid]
            context_chunks.append(child["content"])

            for img_path in self._resolve_chunk_images(child):
                image_paths.append(img_path)

                linked_table = next(
                    (t for t in self.tables_db if t.get("linked_image_path") == img_path),
                    None,
                )
                if linked_table and linked_table not in found_tables:
                    found_tables.append(linked_table)

        for img_path in list(set(image_paths)):
            for t in self.tables_db:
                if t.get("linked_image_path") == img_path and t not in found_tables:
                    found_tables.append(t)

        for t in self.tables_db:
            if t.get("linked_image_path") is None and self._table_matches_query(t, query):
                if t not in found_tables:
                    found_tables.append(t)

        for t in found_tables:
            lip = t.get("linked_image_path")
            if lip:
                image_paths.append(lip)

        urls = [_normalize_image_url(p) for p in set(image_paths) if p]
        return "\n\n".join(context_chunks), urls, found_tables

    def _format_table_context(self, tables: list) -> str:
        if not tables:
            return ""
        parts = ["\nStructured Table Data Context:"]
        for t in tables:
            parts.append(f"[Table from Page {t.get('page', '?')}]")
            for row in t.get("data", []):
                parts.append(
                    " | ".join([str(cell) if cell is not None else "" for cell in row])
                )
        return "\n".join(parts)

    def generate_answer(self, query: str, use_expansion: bool = True):
        if not self._ready:
            return (
                "Knowledge base not indexed yet. Upload a PDF manual using the ingest panel first.",
                [],
                [],
                query,
                [],
            )

        search_query = expand_query(query) if use_expansion else query
        context, images, tables = self.hybrid_search(search_query)
        table_context = self._format_table_context(tables)

        answer = generate_rag_answer(
            question=query,
            context=context,
            table_context=table_context,
        )
        follow_ups = generate_follow_up_questions(query, answer)
        return answer, images, tables, search_query, follow_ups

    def answer_from_image(self, image_path: str):
        from agents import analyze_field_image

        analysis = analyze_field_image(image_path)
        search_query = analysis.search_query
        answer, images, tables, _, _ = self.generate_answer(
            search_query, use_expansion=False
        )
        display_question = (
            f"Field photo — {analysis.equipment_type}. "
            f"Labels: {analysis.visible_labels}. "
            f"Condition: {analysis.condition_notes}"
        ).strip()
        follow_ups = generate_follow_up_questions(display_question, answer)
        return {
            "answer": answer,
            "images": images,
            "tables": tables,
            "search_query": search_query,
            "vision_analysis": analysis.model_dump(),
            "follow_up_queries": follow_ups,
        }