# PDF Vectorization with `uv`, Hugging Face & `pgvector`

A step-by-step record of setting up a Python project with `uv` in VS Code, vectorizing multiple PDFs using a free local Hugging Face embedding model, and storing/querying them in PostgreSQL (`pgvector`) on Neon.

---

## 1. Set Up `uv` in VS Code

1. **Install `uv`** in the VS Code terminal (`Ctrl + ~`):
   - **Windows (PowerShell):**
     ```powershell
     powershell -ExecutionPolicy ByPass -c "irm [https://astral.sh/uv/install.ps1](https://astral.sh/uv/install.ps1) | iex"
     ```
   - **macOS / Linux:**
     ```bash
     curl -LsSf [https://astral.sh/uv/install.sh](https://astral.sh/uv/install.sh) | sh
     ```
   - Restart VS Code and verify with `uv --version`.

2. **Initialize the project** inside your project folder:
   ```bash
   uv init
   uv sync
   ```

3. **Select the virtual environment in VS Code:**
   - Press `Ctrl + Shift + P` (or `Cmd + Shift + P` on macOS).
   - Run **Python: Select Interpreter** and choose your project's `.venv` interpreter.

---

## 2. Install Project Dependencies

Add the required packages for PDF loading, chunking, local Hugging Face embeddings, `pgvector`, and `.env` support:

```bash
uv add langchain-postgres langchain-huggingface langchain-community langchain-text-splitters pypdf sentence-transformers "psycopg[binary]" python-dotenv
```

*(Optional: If installing from an existing `requirements.txt`, run `uv add -r requirements.txt`.)*

---

## 3. Set Up PostgreSQL with `pgvector` (Neon)

1. Create a free project at [neon.com](https://neon.com) and copy the PostgreSQL connection string.
2. Open Neon's **SQL Editor** and enable the `pgvector` extension:
   ```sql
   CREATE EXTENSION IF NOT EXISTS vector;
   ```
3. *(Optional)* Inspect the database inside VS Code:
   - Install Microsoft's **PostgreSQL** extension (`ms-ossdata.vscode-pgsql`).
   - Click the elephant icon in the left sidebar → **Add Connection** → **Connection String** → paste your Neon URL and connect.

---

## 4. Configure Environment Variables (`.env`)

1. Create a `.env` file in the project root (change the prefix from `postgresql://` to `postgresql+psycopg://`):
   ```env
   DATABASE_URL=postgresql+psycopg://neondb_owner:your_password@your-host.neon.tech/neondb?sslmode=require
   ```
2. Add `.env` to `.gitignore` so credentials are never committed:
   ```text
   .env
   ```

---

## 5. Organize Your PDFs

Create a `pdfs/` folder in your project root and place all your PDF files inside it, for example:
- `pdfs/xyz_workplace_policy.pdf`
- `pdfs/xyz_leave_policy.pdf`
- `pdfs/xyz_onboarding_policy.pdf`
- `pdfs/xyz_ethics_compliance.pdf`

---

## 6. Create `ingest.py` (Vectorize & Store PDFs)

Run this script **only** when adding or updating PDFs. It uses `PyPDFDirectoryLoader` to load all PDFs, creates deterministic MD5 IDs to avoid duplicates, embeds them locally with `BAAI/bge-small-en-v1.5` (384 dimensions), and stores them in `pgvector`.

```python
import hashlib
import os
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_postgres import PGVector

load_dotenv()

CONNECTION_STRING = os.getenv("DATABASE_URL")
if not CONNECTION_STRING:
    raise ValueError("DATABASE_URL is not set in the .env file.")

COLLECTION_NAME = "xyz_company_policies"

# 1. Load all PDFs from the pdfs/ folder
loader = PyPDFDirectoryLoader("pdfs/", recursive=True)
docs = loader.load()

if not docs:
    print("No PDF files found in the 'pdfs/' folder.")
    exit()

# 2. Split documents into chunks
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200,
)
chunks = text_splitter.split_documents(docs)
print(f"Loaded {len(docs)} pages and created {len(chunks)} chunks.")

# 3. Generate deterministic IDs to prevent duplicate inserts
chunk_ids = [
    hashlib.md5(
        f"{chunk.metadata.get('source')}_{chunk.metadata.get('page')}_{i}".encode()
    ).hexdigest()
    for i, chunk in enumerate(chunks)
]

# 4. Initialize free local Hugging Face embeddings
embeddings = HuggingFaceEmbeddings(
    model_name="BAAI/bge-small-en-v1.5",
    model_kwargs={"device": "cpu"},
    encode_kwargs={"normalize_embeddings": True},
)

# 5. Store chunks and vectors in pgvector
vector_store = PGVector(
    embeddings=embeddings,
    collection_name=COLLECTION_NAME,
    connection=CONNECTION_STRING,
    use_jsonb=True,
)

vector_store.add_documents(documents=chunks, ids=chunk_ids)
print("Successfully vectorized and stored all PDFs in pgvector!")
```

Run ingestion:
```bash
uv run ingest.py
```

---

## 7. Create `query.py` (Search Without Re-Embedding)

Use a separate script to query your stored vectors anytime without re-running the embedding pipeline:

```python
import os
from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_postgres import PGVector

load_dotenv()

CONNECTION_STRING = os.getenv("DATABASE_URL")
COLLECTION_NAME = "xyz_company_policies"

embeddings = HuggingFaceEmbeddings(
    model_name="BAAI/bge-small-en-v1.5",
    model_kwargs={"device": "cpu"},
    encode_kwargs={"normalize_embeddings": True},
)

vector_store = PGVector(
    embeddings=embeddings,
    collection_name=COLLECTION_NAME,
    connection=CONNECTION_STRING,
    use_jsonb=True,
)

query = "What is the gift limit in the ethics policy?"
results = vector_store.similarity_search(query, k=3)

for i, doc in enumerate(results, 1):
    print(f"\nResult {i} | File: {doc.metadata.get('source')} | Page: {doc.metadata.get('page')}")
    print(doc.page_content[:300])
```

Run a search:
```bash
uv run query.py
```

---

## 8. Verify Stored Vectors in PostgreSQL

Run these SQL queries in the VS Code PostgreSQL extension or Neon SQL Editor:

**List collections and their UUIDs:**
```sql
SELECT * FROM langchain_pg_collection;
```

**Check chunk counts per PDF file:**
```sql
SELECT
    cmetadata->>'source' AS file_name,
    COUNT(*) AS chunk_count
FROM langchain_pg_embedding
GROUP BY file_name
ORDER BY file_name;
```

**Inspect chunks and vector dimensions by collection name:**
```sql
SELECT
    c.name AS collection,
    e.cmetadata->>'page' AS page_num,
    LEFT(e.document, 120) AS chunk_preview,
    vector_dims(e.embedding) AS vector_size
FROM langchain_pg_embedding e
JOIN langchain_pg_collection c
    ON e.collection_id = c.uuid
WHERE c.name = 'xyz_company_policies'
LIMIT 10;
```