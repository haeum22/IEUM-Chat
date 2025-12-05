from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
import json

# 1. 문서 로딩 (너가 실제로 사용하는 문서로 교체해야 함)
with open("documents.json", "r", encoding="utf-8") as f:
    docs = json.load(f)   # 리스트여야 함

# 2. 임베딩 모델 로드
model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')

# 3. 문서 임베딩
embeddings = model.encode(docs)

# 4. 인덱스 생성
dim = embeddings.shape[1]
index = faiss.IndexFlatL2(dim)
index.add(np.array(embeddings))

# 5. 벡터 저장소 저장
faiss.write_index(index, "vector_store.faiss")

print("🎉 벡터 저장소 생성 완료!")
