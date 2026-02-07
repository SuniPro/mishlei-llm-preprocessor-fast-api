from langchain_community.embeddings import OpenAIEmbeddings
from app.config import OPENAI_API_KEY

embeddings = OpenAIEmbeddings(openai_api_key=OPENAI_API_KEY)

"""
    문서 청크 리스트를 OpenAI 임베딩 벡터로 변환하는 함수입니다.
    
    주요 동작:
    1. 입력으로 받은 LangChain Document 객체 리스트(`chunks`)에서 텍스트만 추출합니다.
    2. OpenAIEmbeddings를 이용해 각 텍스트를 임베딩 벡터(1536차원)로 변환합니다.
    3. 원본 Document와 해당 벡터를 (doc, vector) 형태의 튜플로 묶어 리스트로 반환합니다.
    
    반환값:
    - List[Tuple[Document, List[float]]] 형태
    - 후속 `index_chunks()` 함수에서 Elasticsearch에 벡터를 저장할 때 사용됩니다.

    * 참고
    (문서, 벡터) 형태는 일반적인 패턴이며, 해당 사항에 의문이 있을 경우 공식문서 탐독 요망
"""
def embed_chunks(chunks):
    texts = [chunk.page_content for chunk in chunks]
    vectors = embeddings.embed_documents(texts)
    return list(zip(chunks, vectors))
