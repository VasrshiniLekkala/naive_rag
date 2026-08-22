# ============================================================
# NAIVE RAG FROM SCRATCH
# TF Embeddings + Cosine Similarity
# ============================================================


# ============================================================
# STEP 1 — IMPORT LIBRARIES
# ============================================================

import math
import re
from collections import Counter


# ============================================================
# STEP 2 — CREATE 5 SAMPLE DOCUMENTS
# ============================================================

documents = [

    """
    Python is a popular programming language used for data science,
    machine learning, web development, automation and scientific computing.
    Python has a simple syntax and many useful libraries.
    """,

    """
    Machine learning is a branch of artificial intelligence that allows
    computers to learn patterns from data. Supervised learning uses labeled
    data while unsupervised learning finds hidden patterns.
    """,

    """
    Data science combines statistics, programming and domain knowledge
    to extract useful insights from data. Data scientists use Python,
    SQL, machine learning and visualization techniques.
    """,

    """
    Natural language processing allows computers to understand and process
    human language. NLP is commonly used for text classification,
    sentiment analysis, translation and information retrieval.
    """,

    """
    Retrieval augmented generation combines information retrieval with
    language generation. A retrieval system first finds relevant documents
    and then provides the retrieved information to a language model.
    """
]


# ============================================================
# STEP 3 — TEXT CLEANING
# ============================================================

def clean_text(text):

    # Convert everything to lowercase
    text = text.lower()

    # Remove punctuation
    text = re.sub(r"[^a-z0-9\s]", "", text)

    return text


# ============================================================
# STEP 4 — SPLIT DOCUMENTS INTO 15-WORD CHUNKS
# ============================================================

def create_chunks(text, chunk_size=15):

    # Convert text into words
    words = text.split()

    chunks = []

    # Take 15 words at a time
    for i in range(0, len(words), chunk_size):

        chunk = words[i:i + chunk_size]

        # Convert words back to text
        chunks.append(" ".join(chunk))

    return chunks


# ============================================================
# STEP 5 — CREATE CHUNKS FOR ALL DOCUMENTS
# ============================================================

all_chunks = []

for doc_id, document in enumerate(documents):

    chunks = create_chunks(document, 15)

    for chunk_id, chunk in enumerate(chunks):

        all_chunks.append({
            "document_id": doc_id,
            "chunk_id": chunk_id,
            "text": chunk
        })


# ============================================================
# STEP 6 — DISPLAY ALL CHUNKS
# ============================================================

print("=" * 60)
print("DOCUMENT CHUNKS")
print("=" * 60)

for chunk in all_chunks:

    print(
        f"Document {chunk['document_id'] + 1}, "
        f"Chunk {chunk['chunk_id'] + 1}"
    )

    print(chunk["text"])
    print()


# ============================================================
# STEP 7 — CREATE VOCABULARY
# ============================================================

vocabulary = set()

for chunk in all_chunks:

    text = clean_text(chunk["text"])

    words = text.split()

    for word in words:

        vocabulary.add(word)


# Convert set to sorted list
vocabulary = sorted(vocabulary)


# ============================================================
# STEP 8 — CREATE WORD → INDEX MAPPING
# ============================================================

word_to_index = {}

for index, word in enumerate(vocabulary):

    word_to_index[word] = index


# ============================================================
# STEP 9 — DISPLAY VOCABULARY INFORMATION
# ============================================================

print("=" * 60)
print("VOCABULARY")
print("=" * 60)

print("Vocabulary size:", len(vocabulary))

print("\nFirst 20 words:")

for word in vocabulary[:20]:

    print(word, "->", word_to_index[word])


# ============================================================
# STEP 10 — CREATE TF EMBEDDING FUNCTION
# ============================================================

def tf_embedding(text, vocabulary, word_to_index):

    # Create a vector of zeros
    vector = [0] * len(vocabulary)

    # Clean the text
    text = clean_text(text)

    # Convert text into words
    words = text.split()

    # Count word frequencies
    word_counts = Counter(words)

    # Put frequencies into the correct vector positions
    for word, count in word_counts.items():

        if word in word_to_index:

            index = word_to_index[word]

            vector[index] = count

    return vector


# ============================================================
# STEP 11 — CREATE TF EMBEDDINGS FOR ALL CHUNKS
# ============================================================

for chunk in all_chunks:

    chunk["embedding"] = tf_embedding(
        chunk["text"],
        vocabulary,
        word_to_index
    )


# ============================================================
# STEP 12 — CHECK ONE EMBEDDING
# ============================================================

print("\n" + "=" * 60)
print("FIRST CHUNK EMBEDDING")
print("=" * 60)

print("Chunk:")
print(all_chunks[0]["text"])

print("\nEmbedding:")
print(all_chunks[0]["embedding"])


# ============================================================
# STEP 13 — CREATE USER QUERY
# ============================================================

query = "What is machine learning?"


# ============================================================
# STEP 14 — CREATE QUERY EMBEDDING
# ============================================================

query_embedding = tf_embedding(
    query,
    vocabulary,
    word_to_index
)


print("\n" + "=" * 60)
print("QUERY")
print("=" * 60)

print("Query:", query)

print("\nQuery embedding:")
print(query_embedding)


# ============================================================
# STEP 15 — COSINE SIMILARITY FUNCTION
# ============================================================

def cosine_similarity(vector_a, vector_b):

    # Calculate dot product
    dot_product = sum(
        a * b
        for a, b in zip(vector_a, vector_b)
    )

    # Calculate magnitude of vector A
    magnitude_a = math.sqrt(
        sum(a * a for a in vector_a)
    )

    # Calculate magnitude of vector B
    magnitude_b = math.sqrt(
        sum(b * b for b in vector_b)
    )

    # Avoid division by zero
    if magnitude_a == 0 or magnitude_b == 0:

        return 0.0

    # Cosine similarity formula
    similarity = (
        dot_product /
        (magnitude_a * magnitude_b)
    )

    return similarity


# ============================================================
# STEP 16 — TEST COSINE SIMILARITY
# ============================================================

test_a = [1, 2, 3]
test_b = [1, 2, 3]

test_score = cosine_similarity(
    test_a,
    test_b
)

print("\n" + "=" * 60)
print("COSINE SIMILARITY TEST")
print("=" * 60)

print("Similarity:", test_score)


# ============================================================
# STEP 17 — COMPARE QUERY WITH ALL CHUNKS
# ============================================================

results = []

for chunk in all_chunks:

    score = cosine_similarity(
        query_embedding,
        chunk["embedding"]
    )

    results.append({
        "document_id": chunk["document_id"],
        "chunk_id": chunk["chunk_id"],
        "text": chunk["text"],
        "score": score
    })


# ============================================================
# STEP 18 — SORT RESULTS BY SIMILARITY
# ============================================================

results = sorted(
    results,
    key=lambda x: x["score"],
    reverse=True
)


# ============================================================
# STEP 19 — DISPLAY ALL RETRIEVAL RESULTS
# ============================================================

print("\n" + "=" * 60)
print("RETRIEVAL RESULTS")
print("=" * 60)

for result in results:

    print(
        f"Document {result['document_id'] + 1} | "
        f"Chunk {result['chunk_id'] + 1}"
    )

    print("Similarity:", round(result["score"], 4))

    print("Text:", result["text"])

    print("-" * 60)


# ============================================================
# STEP 20 — GET TOP MATCH
# ============================================================

top_result = results[0]


# ============================================================
# STEP 21 — DISPLAY TOP MATCH
# ============================================================

print("\n" + "=" * 60)
print("TOP RETRIEVED CHUNK")
print("=" * 60)

print("Query:")
print(query)

print("\nBest matching document:")
print(top_result["document_id"] + 1)

print("\nBest matching chunk:")
print(top_result["chunk_id"] + 1)

print("\nSimilarity score:")
print(round(top_result["score"], 4))

print("\nRetrieved text:")
print(top_result["text"])


# ============================================================
# STEP 22 — COMPLETE RAG RETRIEVAL FUNCTION
# ============================================================

def retrieve(query, all_chunks, vocabulary, word_to_index):

    # Convert query into TF embedding
    query_vector = tf_embedding(
        query,
        vocabulary,
        word_to_index
    )

    results = []

    # Compare query with every chunk
    for chunk in all_chunks:

        score = cosine_similarity(
            query_vector,
            chunk["embedding"]
        )

        results.append({
            "document_id": chunk["document_id"],
            "chunk_id": chunk["chunk_id"],
            "text": chunk["text"],
            "score": score
        })

    # Sort by highest similarity
    results.sort(
        key=lambda x: x["score"],
        reverse=True
    )

    return results


# ============================================================
# STEP 23 — TEST THE RETRIEVER
# ============================================================

query = "What is data science?"

results = retrieve(
    query,
    all_chunks,
    vocabulary,
    word_to_index
)


# ============================================================
# STEP 24 — DISPLAY TOP 3 RESULTS
# ============================================================

print("\n" + "=" * 60)
print("TOP 3 RETRIEVED RESULTS")
print("=" * 60)

for i, result in enumerate(results[:3]):

    print(f"\nRank {i + 1}")

    print("Document:", result["document_id"] + 1)

    print("Chunk:", result["chunk_id"] + 1)

    print("Similarity:", round(result["score"], 4))

    print("Text:", result["text"])


# ============================================================
# STEP 25 — FINAL SIMPLE RAG FUNCTION
# ============================================================

def naive_rag(query):

    results = retrieve(
        query,
        all_chunks,
        vocabulary,
        word_to_index
    )

    best_result = results[0]

    print("\n" + "=" * 60)
    print("NAIVE RAG RESULT")
    print("=" * 60)

    print("Question:")
    print(query)

    print("\nRetrieved Context:")
    print(best_result["text"])

    print("\nSimilarity Score:")
    print(round(best_result["score"], 4))

    return best_result


# ============================================================
# STEP 26 — RUN FINAL RAG
# ============================================================

query = "What is machine learning?"

result = naive_rag(query)