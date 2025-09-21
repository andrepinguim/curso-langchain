import os
from pathlib import Path
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_core.documents import Document
from langchain_postgres import PGVector

load_dotenv()

for k in ("GOOGLE_API_KEY", "PGVECTOR_URL", "PGVECTOR_COLLECTION"):
    if k not in os.environ:
        raise ValueError(f"Environment variable {k} not set. Please set it in the .env file.")

query = "Tell me about the gpt-5 thinking evaluation and performance results comparing to gpt-4."

embeddings = GoogleGenerativeAIEmbeddings(model="text-embedding-004", google_api_key=os.environ["GOOGLE_API_KEY"])
store = PGVector(
    embeddings=embeddings,
    collection_name=os.getenv("PGVECTOR_COLLECTION"),
    connection=os.getenv("PGVECTOR_URL"),
    use_jsonb=True
)
results = store.similarity_search_with_score(query, k=3)
for i, (doc, score) in enumerate(results, start=1):
    print("="*50)
    print(f"Result {i}, Score: {score:.2f}")
    print("="*50)
    print(f"\nTexto:\n{doc.page_content.strip()}\n")
    print(f"Metadados:\n")
    for k, v in doc.metadata.items():
        print(f"  {k}: {v}")

# -----------------------------------
"""
current_dir = Path(__file__).parent
pdf_path = current_dir / "gpt5.pdf"

docs = PyPDFLoader(str(pdf_path)).load()

splits = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=150,
    add_start_index=False
).split_documents(docs)

if not splits:
    raise ValueError("No document splits were created. Please check the PDF file and splitting parameters.")

enriched = [
    Document(
        page_content=d.page_content,
        metadata={k: v for k, v in d.metadata.items() if v not in (None, "")}
    )
    for d in splits
]
# --> trecho comentado abaixo faz o mesmo que o código acima, mas de forma mais verbosa
# enriched = []
# for d in splits:
#     meta = {k: v for k, v in d.metadata.items() if v not in ("", None)}
#     new_doc = Document(
#         page_content=d.page_content,
#         metadata=meta
#     )
#     enriched.append(new_doc)

ids = [f"doc-{i}" for i in range(len(enriched))]

embeddings = GoogleGenerativeAIEmbeddings(model="text-embedding-004", google_api_key=os.environ["GOOGLE_API_KEY"])

store = PGVector(
    embeddings=embeddings,
    collection_name=os.getenv("PGVECTOR_COLLECTION"),
    connection=os.getenv("PGVECTOR_URL"),
    use_jsonb=True
)

store.add_documents(documents=enriched, ids=ids)
"""