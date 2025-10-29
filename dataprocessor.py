import sys
import os
from pypdf import PdfReader
from chunker import chunk_pages
from embedder import embedded_chunks
from vectorstore import store_in_pinecone

# ✅ Ensure local directory is included in the module path
sys.path.append(os.path.dirname(__file__))

# ✅ Path to your PDF file
pdf_path = r"C:\Users\ACER\Desktop\rag\resources\google.pdf"

def read_pdf(pdf_path):
    """Reads text from all pages of the PDF."""
    if not os.path.exists(pdf_path):
        raise FileNotFoundError(f"❌ PDF not found at path: {pdf_path}")

    reader = PdfReader(pdf_path)
    pages = [page.extract_text() for page in reader.pages if page.extract_text()]

    if not pages:
        raise ValueError("⚠️ No text could be extracted from the PDF. Check if it contains readable text.")
    
    print(f"✅ Extracted {len(pages)} pages from PDF.")
    return pages


def run():
    """Main pipeline to process PDF → chunk → embed → store in Pinecone."""
    print("🚀 Starting PDF data processing...")

    # Step 1: Read PDF
    pages = read_pdf(pdf_path)

    # Step 2: Chunk text for embedding
    print("🔹 Creating text chunks...")
    chunks = chunk_pages(pages, chunk_size=900, chunk_overlap=150)
    print(f"✅ Created {len(chunks)} chunks.")

    # Step 3: Generate embeddings
    print("🔹 Generating embeddings for chunks...")
    embeddings = embedded_chunks(chunks)

    # Step 4: Validate embeddings
    if embeddings is None:
        print("❌ Embedding generation failed. Exiting process.")
        return
    
    if len(embeddings) != len(chunks):
        print(f"⚠️ Warning: Mismatch in chunks ({len(chunks)}) and embeddings ({len(embeddings)}) count.")
    else:
        print(f"✅ Generated embeddings for all {len(embeddings)} chunks.")

    # Step 5: Store embeddings in Pinecone
    print("🔹 Storing embeddings in Pinecone...")
    try:
        store_in_pinecone(chunks, embeddings)
        print("✅ Successfully stored all embeddings in Pinecone!")
    except Exception as e:
        print(f"❌ Error storing embeddings in Pinecone: {e}")

    print("🎯 Processing completed successfully!")


if __name__ == "__main__":
    run()
