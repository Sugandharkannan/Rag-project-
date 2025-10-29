import google.generativeai as genai
import os
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# --- API KEY & MODEL FIXES ---

# 1. Configuration: Use the standard environment variable name (GEMINI_API_KEY).
#    The SDK will automatically pick this up, but we explicitly use os.getenv() for clarity.
#    Note: Removed the hardcoded key value from the os.getenv() call.
API_KEY = os.getenv("GOOGLE_API_KEY") 
if not API_KEY:
    print("FATAL ERROR: GEMINI_API_KEY environment variable not found. Please set it.")
    # Exiting here is safer than trying to configure with a None key
    exit(1)

genai.configure(api_key=API_KEY)

def Query_llm_with_context(query: str, context: str):
    system_content = """You are a helpful assistant for answering user queries based on the provided context. 
    Use the context to provide accurate and relevant answers. 
    Do not make assumptions beyond the context provided. 
    If the context does not contain enough information to answer the query, 
    let the user know that you cannot provide a relevant answer.
    """

    # Combine system instructions and user input
    full_prompt = f"{system_content}\n\nQuery: {query}\n\nContext:\n{context}"

    # 2. MODEL FIX: Changed unavailable model ("gemini-1.5-pro") to stable model ("gemini-2.5-flash")
    # This resolves the 404 NotFound error.
    model = genai.GenerativeModel("gemini-2.5-flash")

    # The rest of the generation logic remains the same
    try:
        print(f"Generating response using {model.model_name}...")
        response = model.generate_content(full_prompt)
        return response.text
    except Exception as e:
        # Catch any remaining API errors
        return f"LLM Generation Error: {e}"

# Example usage
if __name__ == "__main__":
    # This example usage is mocked since the actual RAG components are external.
    # We use a dummy context here.
    dummy_context = "YOLOv8 is an object detection model developed by Ultralytics. It is the latest version in the YOLO (You Only Look Once) series, known for its balance of speed and accuracy."
    
    response = Query_llm_with_context("What is YOLOv8?", dummy_context)
    print("\n--- LLM Response ---")
    print(response)
