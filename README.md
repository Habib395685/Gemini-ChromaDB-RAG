# Gemini Embeddings + ChromaDB RAG Application

## About the Project

This project implements a Retrieval-Augmented Generation (RAG) application using Google's Gemini API and ChromaDB.

It converts text documents into vector embeddings, stores them in a persistent vector database, and retrieves semantically relevant information based on user queries.

The retrieved information is combined with the LLM's pretrained knowledge to generate informative answers.

## Technologies Used

- Python
- Google Gemini API
- Gemini Embedding Model (`gemini-embedding-001`)
- ChromaDB
- Vector Embeddings
- Semantic Search
- Retrieval-Augmented Generation (RAG)

## Key Features

- Generates text embeddings using Gemini.
- Stores vector embeddings in ChromaDB.
- Performs semantic similarity search.
- Retrieves relevant documents dynamically using a distance threshold.
- Uses retrieved context to augment LLM prompts.
- Allows the LLM to use its pretrained knowledge alongside retrieved context.
- Maintains a persistent local vector database.

## Project Architecture

1. Input documents are converted into vector embeddings.
2. Embeddings and original documents are stored in ChromaDB.
3. The user enters a query.
4. Gemini converts the query into an embedding.
5. ChromaDB retrieves semantically relevant documents.
6. Retrieved documents are filtered using cosine distance.
7. The retrieved context and user query are passed to Gemini.
8. Gemini generates the final answer.

## Project Structure

```text
Gemini-ChromaDB-RAG/
│
├── embedding.py
├── rag.py
├── requirements.txt
├── .env
├── .gitignore
└── chroma_db/
```

## Installation and Setup

1. Clone the repository:

```bash
git clone YOUR_REPOSITORY_URL
```

2. Navigate to the project directory:

```bash
cd Gemini-ChromaDB-RAG
```

3. Install dependencies:

```bash
pip install -r requirements.txt
```

4. Create a `.env` file and add your Gemini API key:

```env
GEMINI_API_KEY=your_api_key
```

5. Generate and store document embeddings:

```bash
python embedding.py
```

6. Run the RAG application:

```bash
python rag.py
```

## Learning Outcomes

Through this project, I gained practical experience with:

- Vector embeddings
- Vector databases
- Semantic search
- Cosine distance
- Document retrieval
- Prompt augmentation
- Retrieval-Augmented Generation

## Future Improvements

- PDF document loading
- Text splitting and chunking
- Metadata filtering
- Advanced retrieval techniques
- RAG chatbot interface
- LangChain and LangGraph integration

## Author
Habib Ullah --
AI and Generative AI Enthusiast | Machine Learning | Deep Learning | Python