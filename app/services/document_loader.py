import os
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain_community.document_loaders import PyMuPDFLoader

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))

"""
    유저가 업로드한 PDF 논문을 불러와 LangChain의 Document 형식으로 분할합니다.
    
    주요 동작:
    1. 저장 디렉터리 구성: 사용자 입력(title, chat_room, username)에 따라 논문 저장 경로 구성
    2. PDF 파일 로딩: PyMuPDFLoader를 사용해 각 PDF로부터 페이지별 텍스트 추출
    3. 공백 페이지 필터링: 의미 없는 페이지(page_content가 빈 문자열)를 제거
    4. 청크 분할: RecursiveCharacterTextSplitter를 사용해 의미 단위로 텍스트 분할
       - chunk_size: 각 청크의 최대 문자 수
       - chunk_overlap: 청크 간 겹치는 문자 수 (문맥 유지를 위해)
    
    반환값:
    - List[Document] 형식의 청크 문서들
      각 Document는 다음 구조를 가짐:
        Document(
            page_content="문서 텍스트",
            metadata={
                "source_file": "원본 PDF 파일명",
                "page": 페이지 번호 (PyMuPDFLoader가 부여)
                ...
            }
        )
    
    참고:
    - 현재는 로컬 저장소만 지원하지만, 이후 S3 연동으로 확장 가능
    - PyMuPDFLoader는 임시 선택이며, Unstructured 로더로 교체 예정
"""
def load_and_chunk_all_pdfs(
        title: str,
        chat_room: str,
        username: str,
        storage_dir: str = os.path.join(PROJECT_ROOT, "storage"),
        chunk_size: int = 800,
        chunk_overlap: int = 100
) -> list[Document]:
    not_blank_title = title.replace(' ', '')
    dir_path = os.path.join(storage_dir, f"{not_blank_title}-{chat_room}-{username}")

    print(f"[DEBUG] 📂 dir_path: {dir_path}")
    print(f"[DEBUG] 📄 PDF 파일들: {os.listdir(dir_path)}")

    if not os.path.exists(dir_path):
        os.makedirs(dir_path)
        print(f"[INFO] 생성된 디렉터리: {dir_path}")
        raise ValueError(f"{dir_path}가 새로 생성되었지만 PDF 파일이 없습니다.")

    all_docs = []

    for fname in os.listdir(dir_path):
        if fname.lower().endswith(".pdf"):
            file_path = os.path.join(dir_path, fname)

            """
                PDF 파일을 읽는 핵심 함수입니다.
                unstructured 혹은, langChain의 다른 함수를 사용할 계획이었으나
                LangChain + Python3.13 조합에서 잘못된 NLTK 리소스명을 참조하는 버그가 있어 PyMuPDFLoader로 작업합니다.
                버그 해결 시 다시 전환 예정입니다.
                
                UnstructuredPDFLoader를 사용하는 이유는 문서 구조를 인식할 수 있음은 물론 이미지 해석도 가능하기 떄문입니다.
                * 논문 기반 답변의 신빙성 증가 목적
            """
            loader = PyMuPDFLoader(file_path)
            docs = loader.load()
            for doc in docs:
                doc.metadata["source_file"] = fname
            all_docs.extend(docs)

    if not all_docs:
        raise ValueError(f"PDF 파일이 없습니다: {dir_path}")

    print(f"[DEBUG] 📄 all_docs 로딩 결과: {len(all_docs)}개 문서")

    # 공백 페이지 제거
    filtered_docs = [doc for doc in all_docs if doc.page_content.strip() != ""]
    print(f"[DEBUG] 📄 필터링된 문서 수: {len(filtered_docs)}")

    # 추후 성능 개선시 해당 chunk_size, chunk_overlap은 수정될 예정이며,
    # 현재는 공식 예제의 기본 값을 적용합니다.
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap
    )

    """
        LLM 성능 보존을 위해 의미 보존이 되는 수준까지 텍스트를 분할합니다.
    """
    chunked_documents = splitter.split_documents(filtered_docs)
    print(f"[DEBUG] 🧩 chunk 개수: {len(chunked_documents)}")

    return chunked_documents
