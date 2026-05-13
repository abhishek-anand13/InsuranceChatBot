import faiss
import numpy as np

from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer

import os
from dotenv import load_dotenv
from google import genai

load_dotenv()

client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

model = SentenceTransformer(
    "all-MiniLM-L6-v2",
    local_files_only=True
)


def split_text(text):  # Split the text into smaller chunks for better embedding and retrieva
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=100
    )

    chunks = splitter.split_text(text)

    return chunks


def create_embeddings(chunks): # Create embeddings for the text chunks using a pre-trained model
    embeddings = model.encode(chunks)

    return embeddings


def create_vector_store(embeddings): # Create a FAISS index to store the embeddings for efficient similarity search
    dim = embeddings.shape[1]

    index = faiss.IndexFlatL2(dim)

    index.add(np.array(embeddings))

    return index

def search_chunks(query, index, chunks): # Search for relevant chunks based on the user's query by comparing the query embedding with the stored embeddings in the FAISS index
    query_embedding = model.encode([query])

    distances, indices = index.search(query_embedding, 7)

    results = []

    for i in indices[0]:
        results.append(chunks[i])

    return results

def get_answer(query, results): # prompt engineering part
    context = "\n\n".join(results)

    prompt = f"""
    You are an insurance policy assistant.

    Answer the user's question ONLY from the policy information below.

    If the information is not available in the policy,
    then say:
    "Please contact a human insurance agent for further assistance."

    Policy Information:
    {context}

    User Question:
    {query}
    """

    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt
    )

    return response.text