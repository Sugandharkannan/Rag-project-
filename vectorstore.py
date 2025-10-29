from typing import List
from pinecone import Pinecone
import os
import sys

# ✅ Ensure local directory is in path
sys.path.append(os.path.dirname(__file__))
os.environ["PINECONE_API_KEY"] ="pcsk_5sXSsB_Jb7epFavuoK5XpJBxqCVH94eE1HogoTcgvx1FKiV53xsxtJrprvQYjT6PG47xKU"


# ✅ Get Pinecone API key from environment variable (recommended for safety)
api_key = os.getenv("PINECONE_API_KEY")

if not api_key:
    raise RuntimeError(
        "❌ Pinecone API key not found.\n"
        "Please set it using: setx PINECONE_API_KEY \"your_api_key_here\" (Windows)\n"
        "or export PINECONE_API_KEY=\"your_api_key_here\" (Mac/Linux)"
    )

# ✅ Initialize Pinecone client
try:
    pc = Pinecone(api_key=api_key)
    index = pc.Index("sugu")
    print("✅ Pinecone client initialized successfully.")
except Exception as e:
    raise RuntimeError(f"❌ Failed to initialize Pinecone client: {e}")


def store_in_pinecone(chunks: List[str], embeddings: List[List[float]], namespace: str = ""):
    """Store text chunks with embeddings in Pinecone index"""
    vectors_to_upsert = []

    for i, (chunk, embedding) in enumerate(zip(chunks, embeddings)):
        vector_data = {
            "id": f"chunk_{i}",
            "values": embedding,
            "metadata": {
                "text": chunk,
                "chunk_index": i
            }
        }
        vectors_to_upsert.append(vector_data)

    batch_size = 100
    for i in range(0, len(vectors_to_upsert), batch_size):
        batch = vectors_to_upsert[i:i + batch_size]
        index.upsert(vectors=batch, namespace=namespace)

    print(f"✅ Successfully stored {len(vectors_to_upsert)} chunks in Pinecone.")


def search_in_pinecone(query_vector: List[float], top_k: int = 4, namespace: str = ""):
    """Search for similar chunks in Pinecone index"""
    results = index.query(
        vector=query_vector,
        top_k=top_k,
        include_metadata=True,
        namespace=namespace
    )

    print(f"🔍 Found {len(results.matches)} matches for the query.")

    matched_chunks = []
    for match in results.matches:
        matched_chunks.append(match.metadata.get("text", ""))

    return matched_chunks
