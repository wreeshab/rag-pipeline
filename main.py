import os

from src.impl.chunker import Chunker
from src.impl.datastore import LocalJSONDatastore
from src.impl.embedder_local import  LocalEmbedder
from src.impl.indexer import FAISSIndexer
from src.impl.retriever import Retriever
from src.impl.response_generator import GeminiResponseGenerator
from src.pipeline import RAGPipeline
from src.util import extract_pdf_text
import os
import sys
import traceback
from dotenv import load_dotenv

load_dotenv()

# ------------------------------------------------------------
# CONFIG
# ------------------------------------------------------------

GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY")
# print(GEMINI_API_KEY)
if not GEMINI_API_KEY:
    print("ERROR: GEMINI_API_KEY environment variable not set.")
    sys.exit(1)

DATASTORE_PATH = "data/store.json"
INDEX_PATH = "data/vector.index"
IDMAP_PATH = "data/id_map.pkl"


# ------------------------------------------------------------
# BUILD COMPONENTS
# ------------------------------------------------------------

datastore = LocalJSONDatastore(DATASTORE_PATH)
chunker = Chunker(chunk_size=600, overlap=80)

embedder = LocalEmbedder()

indexer = FAISSIndexer(index_path=INDEX_PATH, idmap_path=IDMAP_PATH)

retriever = Retriever(
    embedder=lambda texts: embedder([t for t in texts]),
    indexer=indexer,
)

generator = GeminiResponseGenerator(api_key=GEMINI_API_KEY)

embed_documents_fn = lambda items: embedder([i.text for i in items])

pipeline = RAGPipeline(
    datastore=datastore,
    chunker=chunker,
    indexer=indexer,
    retriever=retriever,
    generator=generator,
    embed_documents=embed_documents_fn,
)


# ------------------------------------------------------------
# FUNCTIONS
# ------------------------------------------------------------

def ingest_file(path: str):
    """Load a PDF or TXT file, extract text, and ingest into RAG."""
    try:
        if path.lower().endswith(".pdf"):
            print(f"[INFO] Extracting PDF: {path}")
            text = extract_pdf_text(path)
        else:
            print(f"[INFO] Reading text file: {path}")
            with open(path, "r", encoding="utf-8") as f:
                text = f.read()

        print("[INFO] Chunking + embedding + indexing...")
        pipeline.ingest_raw(text)
        print("[SUCCESS] Ingestion completed.")
    except Exception as e:
        print(f"[ERROR] Ingestion failed: {e}")
        traceback.print_exc()


def rebuild_index():
    """Rebuild FAISS index from stored JSON after restart."""
    try:
        print("[INFO] Rebuilding FAISS index from datastore...")
        pipeline.rebuild_index_from_store()
        print("[SUCCESS] Index successfully rebuilt.")
    except Exception as e:
        print(f"[ERROR] Could not rebuild index: {e}")
        traceback.print_exc()


def interactive_query():
    """Interactive chat with the RAG system."""
    print("\nRAG CHAT MODE: Type 'exit' to quit.")

    while True:
        query = input("\nAsk > ").strip()
        if query.lower() in ["exit", "quit"]:
            print("\nGoodbye.")
            break

        try:
            result = pipeline.query(query, top_k=5, return_context=True)
        except Exception as e:
            print(f"[ERROR] Query failed: {e}")
            traceback.print_exc()
            continue

        print("\nANSWER:\n" + result["response"])

        print("\nCONTEXT CHUNKS USED:")
        for i, item in enumerate(result["context"], 1):
            preview = item.text[:180].replace("\n", " ")
            print(f"[{i}] {preview}...")
        print("----------------------------------------------------")


def help_menu():
    print("""
RAG SYSTEM CLI
==============

1. Ingest a PDF or TXT file
2. Query the RAG system
3. Rebuild FAISS index from store.json
4. Show component health
5. Exit
""")


def show_health():
    print("\nComponent Health:\n")
    health = pipeline.health_check()
    for k, v in health.items():
        print(f"{k}: {'OK' if v else 'MISSING'}")
    print()


# ------------------------------------------------------------
# MAIN LOOP
# ------------------------------------------------------------

def main():
    print("\n=== RAG PIPELINE CLI ===")

    while True:
        help_menu()
        choice = input("Choose an option: ").strip()

        if choice == "1":
            path = input("Enter path to PDF/TXT: ").strip()
            if not os.path.exists(path):
                print("Invalid path.")
            else:
                ingest_file(path)

        elif choice == "2":
            try:
                # ensure FAISS index is loaded
                indexer.load_index()
            except:
                print("[WARN] FAISS index not found. Try rebuilding index.")
            interactive_query()

        elif choice == "3":
            rebuild_index()

        elif choice == "4":
            show_health()

        elif choice == "5":
            print("Exiting.")
            break

        else:
            print("Invalid option. Try again.")


if __name__ == "__main__":
    main()
