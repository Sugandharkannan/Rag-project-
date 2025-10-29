import os
import google.generativeai as genai
from google.api_core.exceptions import ResourceExhausted
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Configure Gemini API
genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))

def embed_chunks(chunks):
    """
    Generates embeddings for a list of chunks or a single query string.
    Handles ResourceExhausted error gracefully.
    """
    try:
        if isinstance(chunks, str):
            content_to_embed = [chunks]
        else:
            content_to_embed = chunks

        task_type = "RETRIEVAL_QUERY" if isinstance(chunks, str) else "RETRIEVAL_DOCUMENT"

        print(f"Embedding {len(content_to_embed)} item(s) using {task_type} task type...")

        result = genai.embed_content(
            model="text-embedding-004",
            content=content_to_embed,
            task_type=task_type
        )

        # result["embedding"] contains the embedding vector
        return result["embedding"]

    except ResourceExhausted as e:
        print("\n--- API ERROR: QUOTA EXCEEDED ---")
        print("You have hit your rate limit. Please wait 24 hours or check your billing plan.")
        raise e
    except Exception as e:
        print(f"An unexpected error occurred during embedding: {e}")
        return None
