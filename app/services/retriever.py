from langchain_community.vectorstores import ElasticsearchStore
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from app.config import OPENAI_API_KEY, ELASTICSEARCH_NODE
from app.services.elastic_client import get_elasticsearch_client

# config를 바로 사용해도 되지만, 개발환경에서는 편의성을 위해 직접 지정합니다.
embeddings = OpenAIEmbeddings(openai_api_key=OPENAI_API_KEY)

_vectorstore_cache = {}

"""
    동일한 index에 대해 매번 새로 elasticsearchStore를 만들지 않도록 메모리에 저장하는 함수입니다.
"""
def get_vectorstore(index_name: str) -> ElasticsearchStore:
    if index_name not in _vectorstore_cache:
        _vectorstore_cache[index_name] = ElasticsearchStore(
            es_url=ELASTICSEARCH_NODE,
            index_name=index_name,
            embedding=embeddings,
            vector_query_field="embedding"
        )
    return _vectorstore_cache[index_name]


def index_exists(index_name: str) -> bool:
    es = get_elasticsearch_client()
    return es.indices.exists(index=index_name)

"""
    k-NN 기반의 벡터 검색 함수입니다.
    
    주요 동작:
    1. 자연어 질의(`query`)를 OpenAI Embedding 모델을 통해 임베딩 벡터로 변환합니다.
    2. Elasticsearch에서 `embedding` 필드를 기준으로 k-NN 검색을 수행합니다.
       - 벡터 검색은 인덱스에 저장된 dense_vector 필드(1536차원)에 대해 유사도를 계산합니다.
    3. 검색 결과를 LangChain의 Document 형태로 래핑하여 반환합니다.
    
    반환되는 Document 객체의 metadata에는 다음 정보가 포함됩니다:
    - title: 문서 제목 (PDF 메타데이터 기반)
    - source_file: 원본 PDF 파일명
    - page: 페이지 번호
    - chunk_index: 청크 인덱스
    - score: Elasticsearch 유사도 점수
    
    * 참고
        - 이 함수는 `index_chunks()` 함수에서 정의된 스키마를 기반으로 동작합니다.
        - 인덱스 내에 `embedding` 필드가 없거나 벡터 크기가 맞지 않으면 예외가 발생할 수 있습니다.
"""
def retrieve_relevant_docs(
    query: str,
    index_name: str,
    k: int = 5
) -> list[Document]:
    es = get_elasticsearch_client()

    # 자연어로 된 질문을 벡터로 변환합니다.
    query_vector = embeddings.embed_query(query)

    # langChain에서 제공하는 es Store를 사용해도 되자만
    # Knn 쿼리를 직접 구성하여 제어하는 것이 좀더 효율적이라고 판단했습니다.
    response = es.search(
        index=index_name,
        knn={
            "field": "embedding",
            "query_vector": query_vector,
            # 추후 성능비교를 통해 수치는 조정될 예정입니다.
            "k": k,
            "num_candidates": 50
        },
        _source=[
            "title",
            "source_file",
            "page",
            "chunk_index"
            "content",
        ]
    )

    docs = []
    for hit in response["hits"]["hits"]:
        src = hit["_source"]

        docs.append(
            Document(
                page_content=src.get("content", ""),
                metadata={
                    "title": src.get("title"),
                    "source_file": src.get("source_file"),
                    "page": src.get("page"),
                    "chunk_index": src.get("chunk_index"),
                    "score": hit.get("_score")
                }
            )
        )

    return docs
