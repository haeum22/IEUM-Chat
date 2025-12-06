import os
import requests
from fastapi import FastAPI
from pydantic import BaseModel
from rag import answer_with_rag
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI()

# 🔹 환경변수 기반 프론트엔드 주소
FRONTEND_ORIGINS = os.getenv("FRONTEND_ORIGINS", "http://localhost:5173")

# 🔹 Spring Boot 서버 주소
SPRING_URL = os.getenv("SPRING_URL", "http://localhost:8080/api/users")

# 🔹 문자열을 리스트로 변환
ALLOWED_ORIGINS = [origin.strip() for origin in FRONTEND_ORIGINS.split(",")]

# ⭐ CORS 설정
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173"
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ⭐ 요청 Body 모델
class ChatPayload(BaseModel):
    question: str
    userId: int | None = None


# ⭐ Spring Boot에서 사용자 정보 조회
def get_user_info(user_id):
    if not user_id:
        return None

    try:
        url = f"{SPRING_URL}/{user_id}"
        print(f"📡 Spring 요청 URL: {url}")

        res = requests.get(url)

        if res.status_code == 200:
            print("✅ Spring 응답:", res.json())
            return res.json()

        print("❗ Spring 오류 코드:", res.status_code)
        return None

    except Exception as e:
        print("❗ Spring 연결 실패:", e)
        return None


# ⭐ FastAPI 챗봇 엔드포인트
@app.post("/chat")
async def chat_endpoint(payload: ChatPayload):

    print("📌 받은 userId:", payload.userId)

    # Spring Boot 사용자 정보 조회
    user_info = get_user_info(payload.userId)
    print("📌 사용자 정보:", user_info)

    # RAG + 사용자 정보 기반 답변 생성
    answer = answer_with_rag(
        query=payload.question,
        user_info=user_info
    )

    return {"answer": answer}
