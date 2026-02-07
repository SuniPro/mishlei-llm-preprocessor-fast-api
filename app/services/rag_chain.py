import os
from typing import Tuple
from langchain_core.prompts import PromptTemplate
from langchain_openai import ChatOpenAI
from langchain_core.output_parsers import StrOutputParser
from app.services.retriever import retrieve_relevant_docs
from langchain_core.documents import Document

LLM_MODEL = os.getenv("LLM_MODEL", "gpt-4")
LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0"))
MAX_CONTEXT_TOKENS = int(os.getenv("MAX_CONTEXT_TOKENS", "6000"))

llm = ChatOpenAI(model=LLM_MODEL, temperature=LLM_TEMPERATURE)

RAG_PROMPT = PromptTemplate.from_template("""
[CONTEXT START]
{context}
[CONTEXT END]

위의 논문 기반 정보를 바탕으로 다음 질문에 대해 한국어로 정확하고 친절하게 대답하세요:

질문: {question}
""")

NO_CONTEXT_PROMPT = PromptTemplate.from_template("""
질문: {question}

위 질문에 대한 정보를 찾을 수 없습니다. 사용자에게 다음과 같이 안내하세요:
1. 관련 문서가 업로드되지 않았을 수 있습니다.
2. 다른 키워드로 검색해 보시기 바랍니다.
""")

"""
    컨텍스트 문자열을 최대 토큰 수에 맞춰 잘라주는 함수입니다.

    - OpenAI 모델은 최대 토큰 수 제한이 있으므로,
      검색된 문서 컨텍스트가 너무 길 경우 잘라서 전달해야 합니다.
    - 토큰 수를 정확히 세는 대신, 1토큰 ≒ 4자 기준으로 문자 수를 추정합니다.
"""
def truncate_context(context: str, max_tokens: int = MAX_CONTEXT_TOKENS) -> str:
    estimated_tokens = len(context) // 4 # 대략적인 토큰 수를 추정합니다.
    if estimated_tokens <= max_tokens:
        return context

    chars_to_keep = max_tokens * 4
    truncated = context[:chars_to_keep]
    return truncated + "\n\n[... 내용이 너무 길어 일부가 생략되었습니다 ...]"

"""
    RAG 기반의 답변을 생성하는 메인 함수입니다.

    1. 사용자별 ES 인덱스명을 구성
    2. Elasticsearch에서 query와 유사한 문서 chunk 검색
    3. 검색 결과가 없으면 fallback 응답 생성
    4. 검색된 문서를 context로 사용해 LLM 답변 생성
    5. 결과와 함께 참고한 문서 정보 반환 
"""
def generate_answer(query: str, title: str, chat_room: str, username: str) -> Tuple[str, list]:
    not_blank_title = title.replace(" ", "")

    # 기존의 es 인덱스는 유저가 정한 타이틀, 채팅방, 유저 이름으로 저장되어 있습니다.
    index_name = f"{not_blank_title}-{chat_room}-{username}"

    # ES에서 벡터 검색
    try:
        docs = retrieve_relevant_docs(query, index_name)
    except ValueError as e:
        raise ValueError(f"문서 검색 실패: {str(e)}")
    except Exception as e:
        raise Exception(f"문서 검색 중 오류 발생: {str(e)}")

    # 검색 결과가 없는 경우 fallback 메세지 생성
    if not docs:
        try:
            no_context_chain = NO_CONTEXT_PROMPT | llm | StrOutputParser()
            answer = no_context_chain.invoke({"question": query})
            return answer, []
        except Exception as e:
            raise Exception(f"LLM 응답 생성 실패: {str(e)}")

    # 컨텍스트 구성 및 토큰 제한 적용
    context = "\n\n".join([doc.page_content for doc in docs])
    context = truncate_context(context)

    # 참고한 문서의 정보를 수집합니다.
    # 이 때 수집되는 메타데이터는 index_chunks() 함수에 정의된 스키마에 기인합니다.
    sources = []
    for doc in docs:
        if not isinstance(doc, Document):
            continue
        metadata = getattr(doc, "metadata", {}) or {}
        sources.append({
            "title": metadata.get("title"),
            "source_file": metadata.get("source_file"),
            "page": metadata.get("page"),
            "chunk_index": metadata.get("chunk_index", 0),
            "content": getattr(doc, "page_content", "")
        })

    # LLM 응답 생성
    try:
        # LangChain 방식의 RAG 호출 파이프라인입니다.
        # RAG_PROMPT 에 입력 -> llm 호출 -> StrOutputParser로 결과 반환
        rag_chain = RAG_PROMPT | llm | StrOutputParser()

        # invoke는 LangChain의 동기 실행 메서드입니다. (위의 파이프라인을 실행시킵니다.)
        # 파이프라인에서 최정적으로 llm 이 생성한 자연어 응답만이 answer에 저장됩니다.
        answer = rag_chain.invoke({"context": context, "question": query})
    except Exception as e:
        raise Exception(f"LLM 응답 생성 실패: {str(e)}")

    return answer, sources

