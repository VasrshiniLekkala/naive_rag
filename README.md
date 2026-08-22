# 🧠 Naive RAG From Scratch

A beginner-friendly implementation of **Retrieval-Augmented Generation (RAG)** built completely from scratch using **Python, Term Frequency (TF) embeddings, and Cosine Similarity**.

This project demonstrates the core **retrieval pipeline** behind RAG systems without relying on external embedding models or vector databases.

---

## 📌 What is RAG?

**Retrieval-Augmented Generation (RAG)** is a technique that combines:

1. **Information Retrieval** – finding relevant information from a collection of documents.
2. **Language Generation** – providing the retrieved information to a language model to generate an answer.

In this project, we focus on understanding the **retrieval part of RAG**.

The system converts documents and user queries into numerical vectors and compares them using **Cosine Similarity** to find the most relevant text.

---

## 🚀 Project Workflow

```text
Documents
    ↓
Text Cleaning
    ↓
Document Chunking
    ↓
Vocabulary Creation
    ↓
TF Embeddings
    ↓
User Query
    ↓
Query Embedding
    ↓
Cosine Similarity
    ↓
Rank Results
    ↓
Retrieve Most Relevant Chunk
```

---

## ✨ Features

* 📄 Creates sample documents
* 🧹 Cleans and normalizes text
* ✂️ Splits documents into fixed-size chunks
* 📚 Builds a vocabulary from document chunks
* 🔢 Creates Term Frequency (TF) embeddings
* 🔍 Converts user queries into TF vectors
* 📐 Calculates Cosine Similarity
* 📊 Ranks documents based on similarity scores
* 🏆 Retrieves the most relevant document chunk
* 🔄 Provides a reusable `retrieve()` function
* 🤖 Provides a simple `naive_rag()` retrieval function

---

## 🛠️ Tech Stack

* **Python**
* **Regular Expressions (`re`)**
* **Collections (`Counter`)**
* **Math (`math`)**

No external machine learning or vector database libraries are required.

---

## 📂 Project Structure

```text
naive-rag/
│
├── naive_rag.py
└── README.md
```

---

## 🔬 How It Works

### 1. Sample Documents

The project starts with five sample documents covering topics such as:

* Python
* Machine Learning
* Data Science
* Natural Language Processing
* Retrieval-Augmented Generation

The documents are stored as text strings inside the Python program.

---

### 2. Text Cleaning

The `clean_text()` function:

* Converts text to lowercase
* Removes punctuation
* Keeps alphanumeric characters and spaces

```python
def clean_text(text):
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", "", text)
    return text
```

---

### 3. Document Chunking

Each document is divided into **15-word chunks**.

```python
def create_chunks(text, chunk_size=15):
    words = text.split()
    chunks = []

    for i in range(0, len(words), chunk_size):
        chunk = words[i:i + chunk_size]
        chunks.append(" ".join(chunk))

    return chunks
```

Chunking makes it possible to retrieve smaller and more relevant sections instead of processing an entire document at once.

---

### 4. Vocabulary Creation

A vocabulary is created from all words appearing in the document chunks.

Each word receives an index:

```text
word → index
```

This allows text to be represented as numerical vectors.

---

### 5. TF Embeddings

The project uses **Term Frequency (TF)** to represent each chunk.

For example:

```text
"machine learning machine"

machine → 2
learning → 1
```

The word frequencies are stored in a vector according to the vocabulary index.

---

### 6. Query Embedding

When the user enters a query such as:

```text
What is machine learning?
```

the query is converted into the same TF vector representation used for the document chunks.

---

### 7. Cosine Similarity

The query vector is compared with every document chunk using **Cosine Similarity**.

The formula is:

```text
cosine_similarity(A, B)
=
(A · B) / (||A|| × ||B||)
```

A higher similarity score means the query and document chunk are more similar in terms of their word-frequency representation.

---

### 8. Ranking Retrieved Results

All chunks are compared with the query and sorted in descending order based on their similarity scores.

The system can then return:

```text
Rank 1 → Most relevant chunk
Rank 2 → Second most relevant chunk
Rank 3 → Third most relevant chunk
```

---

## 💡 Example

Input query:

```text
What is machine learning?
```

The system searches through the document chunks and identifies the chunk related to machine learning as the most relevant result.

The final output contains:

* Query
* Retrieved context
* Similarity score

---

## ▶️ How to Run

### 1. Clone the repository

```bash
git clone <your-repository-url>
```

### 2. Navigate to the project

```bash
cd naive-rag
```

### 3. Run the Python file

```bash
python naive_rag.py
```

No additional Python packages are required.

---

## 📚 Learning Outcomes

By building this project, you can understand the fundamentals of:

* Text preprocessing
* Document chunking
* Vocabulary creation
* Vector representations
* Term Frequency
* Cosine Similarity
* Information retrieval
* Similarity-based ranking
* Basic RAG architecture

---

## ⚠️ Limitations

This is intentionally a **naive RAG implementation** designed for learning.

It does not use:

* Semantic embeddings
* Transformer models
* LLMs
* Vector databases
* FAISS
* ChromaDB
* LangChain
* LlamaIndex
* Reranking models

Because it uses TF-based representations, retrieval mainly depends on **word overlap** rather than deeper semantic meaning.

---

## 🔮 Future Improvements

Possible improvements include:

* [ ] Replace TF embeddings with modern sentence embeddings
* [ ] Add a vector database
* [ ] Integrate an LLM for answer generation
* [ ] Support PDF/document uploads
* [ ] Add semantic search
* [ ] Add top-k retrieval configuration
* [ ] Add a web interface using Streamlit
* [ ] Add evaluation metrics for retrieval quality
* [ ] Compare TF retrieval with embedding-based retrieval

---

## 🎯 Purpose

This project was created to understand **how RAG retrieval works internally**, before moving toward production-level implementations using embeddings, vector databases, and large language models.

> **Learning RAG from the ground up — one retrieval step at a time.**

---

## 👩‍💻 Author

**Naga Varshini**

B.Tech Computer Science (AI/ML) Student
Interested in **Frontend Development, AI/ML, and Generative AI**.

---

⭐ If you found this project useful, consider giving the repository a star!

