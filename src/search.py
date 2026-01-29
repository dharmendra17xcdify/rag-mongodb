from src.embedding import get_embedding
from src.vector_store import collection
import os
from dotenv import load_dotenv

load_dotenv()

class RAGSearch:
    def get_query_results(self, query):
        """Gets results from a vector search query."""

        query_embedding = get_embedding(query, input_type="query")
        # print(query_embedding)
        pipeline = [
            {
                "$vectorSearch": {
                    "index": "vector_index",
                    "queryVector": query_embedding,
                    "path": "embedding",
                    "numCandidates": 100,
                    "limit": 5
                }
            }, {
                "$project": {
                    "_id": 0,
                    "text": 1
                }
            }
        ]

        results = collection.aggregate(pipeline)
        
        array_of_results = []
        for doc in results:
            array_of_results.append(doc)
        return array_of_results

    def chat(self, query: str):
        context_docs = self.get_query_results(query)
        context_string = " ".join([doc["text"] for doc in context_docs])

        prompt = f"""Use the following pieces of context to answer the question at the end.
        {context_string}
        Question: {query}
        """

        print("--- Context Found ---")
        print(context_string[:500] + "...")
        print("--- End Context ---")
        
        # Check for HuggingFace Token
        hf_token = os.getenv("HUGGINGFACEHUB_API_TOKEN")
        
        if hf_token:
            try:
                from langchain_huggingface import HuggingFaceEndpoint
                import traceback
                
                # Using a popular free instruction-tuned model
                print("Connecting to HuggingFace Endpoint...")
                llm = HuggingFaceEndpoint(
                    repo_id="google/flan-t5-large", 
                    task="text2text-generation",
                    huggingfacehub_api_token=hf_token
                )
                response = llm.invoke(prompt)
                print("LLM Response:")
                print(response)
                return response
            except Exception as e:
                print(f"Error invoking HuggingFace LLM: {e}")
                traceback.print_exc()
                return f"Error: {e}"
        else:
            print("HUGGINGFACEHUB_API_TOKEN not found or not set in .env")
            return "Please set your HUGGINGFACEHUB_API_TOKEN in .env to use the free LLM."
