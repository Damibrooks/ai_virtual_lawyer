import os
import json
import openai
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

VECTOR_STORE = "vectors.json"

def get_embedding(text):
    response = openai.Embedding.create(
        input=text,
        model="text-embedding-ada-002"
    )
    return response["data"][0]["embedding"]

def embed_and_store(filepath):
    with open(filepath, "r", encoding="utf-8") as f:
        text = f.read()
    embedding = get_embedding(text)
    item = {"filename": os.path.basename(filepath), "embedding": embedding}
    data = []
    if os.path.exists(VECTOR_STORE):
        with open(VECTOR_STORE, "r") as f:
            data = json.load(f)
    data.append(item)
    with open(VECTOR_STORE, "w") as f:
        json.dump(data, f)

def query_documents(query):
    query_embedding = get_embedding(query)
    if not os.path.exists(VECTOR_STORE):
        return "No documents available."
    with open(VECTOR_STORE, "r") as f:
        data = json.load(f)
    embeddings = np.array([item["embedding"] for item in data])
    similarities = cosine_similarity([query_embedding], embeddings)[0]
    best_match_index = int(np.argmax(similarities))
    return f"Based on {data[best_match_index]['filename']}"
