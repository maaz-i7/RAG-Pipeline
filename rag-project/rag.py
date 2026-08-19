from fastembed import TextEmbedding
import numpy as np

# loads text from .txt file
def load_document(path):
    with open(path, "r", encoding="utf-16") as file:
        return file.read()

# removes extra spaces and new line characters
def preprocess_text(text):
    return " ".join(text.split())

# breaks the text into chunks of size 'chunk_size' with overlap of 'overlap'
def chunk_text(text, chunk_size=200, overlap=50):
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")

    chunks = []
    start = 0

    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start += chunk_size - overlap

    return chunks

# calculates cosine similarity between two vectors
def cosine_similarity(a, b):
    return np.dot(a, b) / (np.linalg.norm(a)*np.linalg.norm(b))

# updates vector_store
def update_vector_store(vector_store, chunks, embeddings, source_file):
    if len(chunks) != len(embeddings):
        raise ValueError("Number of chunks and embeddings must match")
    
    n = len(chunks)
    for i in range(n):
        vector_store.append(
            {
                "text": chunks[i],
                "embedding": embeddings[i],
                "metadata": {
                    "source": source_file
                }
            }
        )

# returns the top-k relevant data from vector_store
def retrieve(query, vector_store, embedding_model, k=3):

    query_embedding = list(embedding_model.embed([query]))[0]
    chunks_scores = []

    for i in range(len(vector_store)):
        chunk_embedding = vector_store[i]["embedding"]
        score = cosine_similarity(query_embedding, chunk_embedding)
        chunks_scores.append((score, i))

    chunks_scores.sort(reverse=True)

    k = min(k, len(vector_store))
    top_k_data = []

    for i in range(k):
        idx = chunks_scores[i][1]
        result = vector_store[idx].copy()
        result["score"] = chunks_scores[i][0]
        top_k_data.append(result)

    return top_k_data

# builds the context from the retrieved_documents
def build_context(retrieved_documents):
    return "\n\n".join(
        document["text"]
        for document in retrieved_documents
    )



source_file = "company.txt"
chunk_size = 100 
overlap = 10
k = 5
embedding_model = TextEmbedding(model_name="BAAI/bge-small-en-v1.5")


text = load_document(f"./rag-project/documents/{source_file}")
clean_text = preprocess_text(text)
chunks = chunk_text(clean_text, chunk_size, overlap)
chunk_embeddings = list(embedding_model.embed(chunks))

vector_store = []
update_vector_store(vector_store, chunks, chunk_embeddings, source_file)

query = "Why is a gradual approach useful when modernizing a company's technology?"

top_k_data = retrieve(query, vector_store, embedding_model, k)
context = build_context(top_k_data)

print(context)












# print(chunk_embeddings)

# print(type(chunk_embeddings))

# print(len(chunks))
# print(len(chunk_embeddings))

# This particular model produces a 384-dimensional embedding
# print(chunks[0])
# print(chunk_embeddings[0])

# User question
#       ↓
# Question embedding
#       ↓
# Compare with every chunk embedding
#       ↓
# Similarity score
#       ↓
# Sort by score
#       ↓
# Top-K chunks