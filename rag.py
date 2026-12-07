
import os
from pathlib import Path
from dotenv import load_dotenv
from google import genai
import chromadb

# --------------------------------
# 1. Load environment variables
# --------------------------------

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError("GEMINI_API_KEY not found!")

# Initialize Gemini client
gemini_client = genai.Client(api_key=api_key)

# --------------------------------
# 2. Connect to existing ChromaDB
# --------------------------------

db_path = Path(__file__).parent / "chroma_db"

chroma_client = chromadb.PersistentClient(
    path=str(db_path)
)

collection = chroma_client.get_collection(
    name="my_documents"
)

# --------------------------------
# 3. Take user query
# --------------------------------

query = input("\nAsk your question: ")

# --------------------------------
# 4. Convert query into embedding
# --------------------------------

query_response = gemini_client.models.embed_content(
    model="gemini-embedding-001",
    contents=query,
    config={
        "task_type": "RETRIEVAL_QUERY"
    }
)

query_embedding = query_response.embeddings[0].values



# --------------------------------
# 5. Retrieve candidate documents
# --------------------------------

total_docs = collection.count()

results = collection.query(
    query_embeddings=[query_embedding],
    n_results=min(10, total_docs),
    include=["documents", "distances"]
)

# --------------------------------
# 6. Filter documents by distance
# --------------------------------

DISTANCE_THRESHOLD = 0.32

retrieved_documents = []

print("\nCandidate Document Distances:")
print("-" * 50)

for document, distance in zip(
    results["documents"][0],
    results["distances"][0]
):

    print(f"Distance: {distance:.4f}")

    if distance <= DISTANCE_THRESHOLD:
        retrieved_documents.append(document)
        print("Status: ACCEPTED")
    else:
        print("Status: REJECTED")

    print("-" * 50)


# --------------------------------
# 7. Prepare retrieved context
# --------------------------------

context = "\n\n".join(retrieved_documents)

print("\nRelevant Documents Retrieved:", len(retrieved_documents))

print("\nRetrieved Context:")
print(context if context else "No relevant documents found.")


# --------------------------------
# 8. Prepare augmented prompt
# --------------------------------

prompt = f"""
You are an intelligent AI assistant.

Your primary responsibility is to answer the user's
question using your pretrained knowledge.

You are also provided with retrieved documents
from a vector database.

Instructions:

1. Use your own knowledge to answer the question.
2. Treat retrieved documents as supplementary information.
3. Do not restrict your answer to the retrieved context.
4. If retrieved context is irrelevant, ignore it.
5. Combine relevant retrieved information with your
   own knowledge when useful.
6. If you are uncertain, acknowledge it.

RETRIEVED CONTEXT:

{context if context else "No relevant documents found."}

USER QUESTION:

{query}

Provide a clear and informative answer.
"""


# --------------------------------
# 9. Generate answer
# --------------------------------

response = gemini_client.models.generate_content(
    model="gemini-3.5-flash-lite",
    contents=prompt
)


# --------------------------------
# 10. Display final answer
# --------------------------------

print("\n" + "=" * 50)
print("RAG GENERATED ANSWER")
print("=" * 50)

print(response.text)
