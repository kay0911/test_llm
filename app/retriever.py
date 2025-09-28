import pandas as pd
from app.database import BOOKS_FILE

from langchain.docstore.document import Document
from langchain_community.vectorstores import FAISS
from langchain_community.retrievers import BM25Retriever
from langchain.retrievers import EnsembleRetriever
from langchain_huggingface import HuggingFaceEmbeddings

embedding = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

BOOKS_CSV = BOOKS_FILE

def load_books_from_csv():
    df = pd.read_csv(BOOKS_CSV)

    docs = []
    for _, row in df.iterrows():
        content = (
            f"Title: {row['title']}\n"
            f"Author: {row['author']}\n"
            f"Price: {row['price']}$\n"
            f"Stock: {row['stock']}\n"
            f"Category: {row['category']}"
        )
        metadata = {
            "book_id": row["book_id"],
            "title": row["title"],
            "author": row["author"],
            "category": row["category"],
            "price": row["price"],
            "stock": row["stock"],
        }
        docs.append(Document(page_content=content, metadata=metadata))

    return docs

def build_books_retriever(k: int = 2):
    # Load book documents
    docs = load_books_from_csv()

    print(f"✅ Loaded {len(docs)} books from CSV")

    # FAISS retriever
    texts = [doc.page_content for doc in docs]
    metadatas = [doc.metadata for doc in docs]
    faiss_vectorstore = FAISS.from_texts(texts=texts, embedding=embedding, metadatas=metadatas)
    faiss_retriever = faiss_vectorstore.as_retriever(search_kwargs={"k": k})

    # BM25 retriever
    bm25_retriever = BM25Retriever.from_documents(docs)
    bm25_retriever.k = k

    # Ensemble retriever
    ensemble = EnsembleRetriever(
        retrievers=[faiss_retriever, bm25_retriever],
        weights=[0.5, 0.5]
    )

    return ensemble

