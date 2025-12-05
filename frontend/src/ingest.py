import os
import pickle
import faiss
import numpy as np
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

client = OpenAI()   # ★★★ openai 2.x 문법 / proxies 오류 절대 안 남

EMBED_MODEL = "text-embedding-3-small"


def get_embedding(text: str):
    response = client.embeddings.create(
        model=EMBED_MODEL,
        input=text
    )
    return response.data[0].embedding


def load_documents(path="data"):
    docs = []
    for root, dirs, files in os.walk(path):
        for file in files:
            if file.endswith(".txt") or file.endswith(".md"):
                with open(os.path.join(root, file), "r", encoding="utf-8") as f:
                    docs.append(f.read())
    return docs


def chunk_text(text, max_len=300):
    sentences = text.split("\n")
    chunks = []
    current = ""
    for s in sentences:
        if len(current + s) > max_len:
            chunks.append(current)
            current = s
        else:
            current += " " + s
    if current.strip():
        chunks.append(current)
    return chunks


if __name__ == "__main__":
    docs = load_documents()

    chunks = []
    for d in docs:
        chunks += chunk_text(d)

    embeddings = [get_embedding(c) for c in chunks]

    dim = len(embeddings[0])
    index = faiss.IndexFlatL2(dim)
    index.add(np.array(embeddings).astype("float32"))

    faiss.write_index(index, "vector_store.faiss")

    with open("embeddings.pkl", "wb") as f:
        pickle.dump(chunks, f)

    print("🔥 OpenAI 기반 임베딩 구축 완료!")
