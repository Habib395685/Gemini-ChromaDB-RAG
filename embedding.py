
import os
from dotenv import load_dotenv
from google import genai
import chromadb

# --------------------------------
# 1. Load API key
# --------------------------------

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError("GEMINI_API_KEY not found in .env file")

# Initialize Gemini client
gemini_client = genai.Client(api_key=api_key)

# --------------------------------
# 2. Initialize ChromaDB
# --------------------------------

chroma_client = chromadb.PersistentClient(
    path="./chroma_db"
)

collection = chroma_client.get_or_create_collection(
    name="my_documents",
    metadata={"hnsw:space": "cosine"}
)

# --------------------------------
# 3. Prepare documents
# --------------------------------


documents = [
    """
    Machine Learning is a subset of Artificial Intelligence.
    It allows computers to learn patterns from data and make
    predictions without being explicitly programmed.
    Traditional machine learning algorithms include decision
    trees, random forests, KNN, and support vector machines.
    Machine learning often requires manual feature extraction.
    """,

    """
    Deep Learning is a subset of Machine Learning.
    It uses artificial neural networks with multiple hidden
    layers to learn complex patterns automatically.
    Deep learning models include CNNs, RNNs, and Transformers.
    They generally require large amounts of training data
    and computational resources.
    """,

    """
    The main difference between Machine Learning and Deep
    Learning is their learning approach and architecture.
    Machine Learning often relies on manual feature engineering
    and can work effectively with smaller datasets.
    Deep Learning automatically learns hierarchical features
    using multiple neural network layers and generally requires
    more data and computational power.
    """,

    """
    Artificial Intelligence is a broad field of computer science
    that focuses on creating machines capable of performing
    tasks that normally require human intelligence.
    Machine Learning and Deep Learning are both subfields
    of Artificial Intelligence.
    """,
    """Babar Azam is a Pakistani Player"""
]


ids = [f"doc_{i}" for i in range(len(documents))]

# --------------------------------
# 4. Generate document embeddings
# --------------------------------

response = gemini_client.models.embed_content(
    model="gemini-embedding-001",
    contents=documents,
    config={
        "task_type": "RETRIEVAL_DOCUMENT"
    }
)

document_embeddings = [
    embedding.values for embedding in response.embeddings
]

# --------------------------------
# 5. Store embeddings in ChromaDB
# --------------------------------

collection.upsert(
    ids=ids,
    documents=documents,
    embeddings=document_embeddings
)

print("Documents successfully stored in ChromaDB!")

# --------------------------------
# 6. Take user query
# --------------------------------

query = input("\nEnter your search query: ")

# --------------------------------
# 7. Convert query into embedding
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
# 8. Perform semantic search
# --------------------------------

results = collection.query(
    query_embeddings=[query_embedding],
    n_results=3
)

# --------------------------------
# 9. Display results
# --------------------------------

print("\nSemantic Search Results:")
print("-" * 50)

for i, document in enumerate(results["documents"][0]):
    distance = results["distances"][0][i]

    print(f"\nResult {i+1}:")
    print("Document:", document)
    print("Distance:", distance)
