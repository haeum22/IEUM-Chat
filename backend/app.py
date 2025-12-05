import os
import requests
from fastapi import FastAPI
from pydantic import BaseModel
from rag import answer_with_rag
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI()

# 🔹 환경변수 기반 설정
FRONTEND_ORIGINS = os.getenv("FRONTEND_ORIGINS", "http://localhost:5173")
SPRING_URL = os.getenv("SPRING_URL", "http://localhost:8082/api/users")

# 문자열을 리스트로 변환
ALLOWED_ORIGINS = [o.strip() for o in FRONTEND_ORIGINS.split(",") if o.strip()]

# ⭐ CORS 적용
app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 📌 요청 구조
class ChatPayload(BaseModel):
    question: str
    userId: int | None = None


# ⭐ Spring Boot로 사용자 정보 요청
def get_user_info(user_id):
    if not user_id:
        return None

    try:
        url = f"{SPRING_URL}/{user_id}"
        print(f"📡 Spring 요청: {url}")
        res = requests.get(url)

        if res.status_code == 200:
            print("✅ SpringBoot 사용자 정보:", res.json())
            return res.json()

        print("❗ SpringBoot 에러 코드:", res.status_code)
        return None

    except Exception as e:
        print("❗ SpringBoot 연결 오류:", e)
        return None


# ⭐ FastAPI 챗봇 엔드포인트
@app.post("/chat")
async def chat_endpoint(payload: ChatPayload):

    print("📌 받은 userId:", payload.userId)

    # Spring에서 유저 정보 조회
    user_info = get_user_info(payload.userId)
    print("📌 사용자 정보:", user_info)

    # RAG 실행
    answer = answer_with_rag(
        query=payload.question,
        user_info=user_info,
    )

    return {"answer": answer}
