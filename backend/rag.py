import os
import pickle
import faiss
import numpy as np
import requests
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

EMBED_MODEL = "text-embedding-3-small"
CHAT_MODEL = "gpt-4o-mini"

# 🔹 Environment 기반 Spring 서버 주소
SPRING_URL = os.getenv("SPRING_URL", "http://localhost:8082/api/users")

# 🔹 Spring 서버에서 사용자 정보 가져오기
def get_user_info(user_id: int):
    try:
        url = f"{SPRING_URL}/{user_id}"
        response = requests.get(url)
        if response.status_code == 200:
            return response.json()
    except Exception:
        pass
    return None


# 🔹 텍스트 → embedding
def get_embedding(text: str):
    response = client.embeddings.create(
        model=EMBED_MODEL,
        input=text
    )
    return np.array(response.data[0].embedding, dtype="float32")


# 🔹 RAG: FAISS 검색
def search_faiss(query, top_k=3):
    index = faiss.read_index("vector_store.faiss")

    with open("embeddings.pkl", "rb") as f:
        chunks = pickle.load(f)

    query_vec = get_embedding(query)
    D, I = index.search(np.array([query_vec]), top_k)

    return [chunks[i] for i in I[0]]


# 🔥 사용자 정보 + RAG 기반 답변 생성
def answer_with_rag(query, user_info=None):

    retrieved = search_faiss(query)

    persona = ""
    if user_info:
        persona += f"이름: {user_info.get('username')}\n"
        persona += f"성별: {user_info.get('gender')}\n"
        persona += f"생일: {user_info.get('birthday')}\n"
        persona += f"체질: {user_info.get('constitution')}\n"

    prompt = f"""
너는 사상체질 기반 개인화 건강 챗봇이다.

# 사용자 정보
{persona}

# RAG 문서에서만 답변해야 한다 (지어내기 금지)
Retrieved Context:
{retrieved}

# 사용자 질문
{query}

# 답변 규칙
- 체질(태양인/소양인/태음인/소음인)에 맞춰 답변한다
- 성별, 생일 등 사용자 정보도 참고한다
- RAG 문서에 없는 정보는 "해당 정보는 문서에 없습니다"라고 말한다
"""

    response = client.chat.completions.create(
        model=CHAT_MODEL,
        messages=[{"role": "user", "content": prompt}]
    )

    return response.choices[0].message.content
