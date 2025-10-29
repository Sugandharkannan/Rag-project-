from embedder import embed_chunks
from vectorstore import search_in_pinecone 
from llm import Query_llm_with_context
def process_user_query(query: str):
    # embed the user query to create a vector representator
    query_vector = embed_chunks(query)
    # search the vector DB to find the top matching chunks related to the users questions
    matched_chunks = search_in_pinecone(query_vector)
    # send the user query and the search results (query + context) to the llm generating response 
    generated_response = Query_llm_with_context(query, matched_chunks)
    print(generated_response)
if __name__ =="__main__":
    user_query = "what is the main contentin the pdf"
    process_user_query(user_query)
