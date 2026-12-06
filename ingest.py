import os
import hashlib
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_postgres import PGVector

# 1. Load variables from .env into the environment
load_dotenv()

CONNECTION_STRING = os.getenv("DATABASE_URL")
if not CONNECTION_STRING:
    raise ValueError("DATABASE_URL is not set in the .env file.")

COLLECTION_NAME = "xyz_company_policies"


# 2. Load all PDFs from the 'pdfs' folder (set recursive=True to include subfolders)
loader = PyPDFDirectoryLoader("pdfs/", recursive=True)
docs = loader.load()

if not docs:
    print("No PDF files found in the 'pdfs/' folder.")
    exit()

# 3. Split all loaded pages into chunks
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)
chunks = text_splitter.split_documents(docs)
print(f"Loaded {len(docs)} total pages across your PDFs and created {len(chunks)} chunks.")

# 4. Generate deterministic IDs for each chunk to prevent duplicates on re-runs
chunk_ids = [
    hashlib.md5(
        f"{chunk.metadata.get('source')}_{chunk.metadata.get('page')}_{i}".encode()
    ).hexdigest()
    for i, chunk in enumerate(chunks)
]

# 5. Initialize the free local Hugging Face embedding model
embeddings = HuggingFaceEmbeddings(
    model_name="BAAI/bge-small-en-v1.5",
    model_kwargs={"device": "cpu"},
    encode_kwargs={"normalize_embeddings": True},
)

# 6. Connect to pgvector and store all chunks
vector_store = PGVector(
    embeddings=embeddings,
    collection_name=COLLECTION_NAME,
    connection=CONNECTION_STRING,
    use_jsonb=True,
)

vector_store.add_documents(documents=chunks, ids=chunk_ids)
print("Successfully vectorized and stored all PDFs in pgvector!")

# 7. Test search across all PDFs
query = "What are the key topics covered?"
results = vector_store.similarity_search(query, k=3)

print("\n--- Top Matching Chunks ---")
for i, doc in enumerate(results, 1):
    print(f"\nResult {i} | File: {doc.metadata.get('source')} | Page: {doc.metadata.get('page')}")
    print(doc.page_content[:250])