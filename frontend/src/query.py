import os
import pickle
import faiss
import numpy as np
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

EMBED_MODEL = "text-embedding-3-small"
CHAT_MODEL = "gpt-4o-mini"   # 또는 네가 쓰는 모델 이름

def get_embedding(text: str):
    response = client.embeddings.create(
        model=EMBED_MODEL,
        input=text
    )
    return np.array(response.data[0].embedding, dtype="float32")


def search_faiss(query, top_k=3):
    # Load FAISS
    index = faiss.read_index("vector_store.faiss")

    # Load chunks
    with open("embeddings.pkl", "rb") as f:
        chunks = pickle.load(f)

    query_vec = get_embedding(query)
    D, I = index.search(np.array([query_vec], dtype="float32"), top_k)

    results = [chunks[i] for i in I[0]]
    return results


def answer_with_rag(query):
    retrieved = search_faiss(query)

    prompt = f"""
Below is retrieved knowledge:

{retrieved}

Now answer USER question using ONLY the information above.
User question: {query}
"""

    response = client.chat.completions.create(
        model=CHAT_MODEL,
        messages=[{"role": "user", "content": prompt}]
    )

    return response.choices[0].message.content


if __name__ == "__main__":
    while True:
        q = input("질문 입력: ")
        print(answer_with_rag(q))
        print("-" * 50)
