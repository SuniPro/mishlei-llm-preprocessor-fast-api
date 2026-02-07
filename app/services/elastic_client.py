from elasticsearch import Elasticsearch
from elasticsearch.helpers import bulk
from app.config import ELASTICSEARCH_NODE

_es_client = None

def get_elasticsearch_client():
    global _es_client
    if _es_client is None:
        _es_client = Elasticsearch(
            ELASTICSEARCH_NODE,
            headers={"Accept": "application/vnd.elasticsearch+json; compatible-with=8"}
        )
    return _es_client

def close_elasticsearch_client():
    global _es_client
    if _es_client is not None:
        _es_client.close()
        _es_client = None

"""
    Embed된 문서 청크들을 Elasticsearch에 벡터 기반 검색이 가능하도록 인덱싱하는 함수입니다.

    주요 동작:
    RAG 파이프라인의 '저장 단계'에 해당하며,
    PDF → Chunk → Embedding 처리 이후 생성된 결과를
    Elasticsearch의 dense_vector 필드에 저장하는 역할을 수행합니다.

    - content: 청크의 텍스트 본문
    - embedding: OpenAI Embeddings로 생성된 벡터
    - doc.metadata: 페이지 번호, 원본 파일명 등 문서 고유 메타데이터
    - metadata: title, chat_room, username 등 상위 컨텍스트 메타데이터
    - chunk_index: 문서 내 청크 순서를 나타내는 인덱스
    
    * 참고 1
        - 이 함수는 `retrieve_relevant_docs()` 함수와 강하게 연관되어 있습니다.
        - 두 함수는 다음 필드 구조를 공유해야 합니다:
            * "embedding": dense_vector 필드 (벡터 검색 대상)
            * "content": 원본 텍스트 (LLM 컨텍스트로 사용)
            * "metadata": 검색 결과로 사용자에게 보여질 부가 정보

        - 필드명이 변경되면 검색 단계에서도 반드시 동일하게 변경되어야 하며,
          인덱싱 시 누락된 메타데이터는 LLM 응답 구성 시 정보 부족을 초래할 수 있습니다.

    * 참고 2
        See `retrieve_relevant_docs(query, index_name, k=5)` in `retriever.py`
        → 이 함수는 본 함수에서 정의된 필드 스키마를 기반으로 k-NN 검색을 수행합니다.
"""
def index_chunks(index_name: str, embedded_chunks: list, metadata: dict):
    es = get_elasticsearch_client()

    actions = []
    for i, (doc, vector) in enumerate(embedded_chunks):
        action = {
            "_index": index_name,
            "_source": {
                "content": doc.page_content,
                "embedding": vector,
                **doc.metadata,
                **metadata,
                "chunk_index": i
            }
        }
        actions.append(action)

    success, failed = bulk(es, actions, raise_on_error=False)

    if failed:
        raise Exception(f"Failed to index {len(failed)} documents")

    return success
