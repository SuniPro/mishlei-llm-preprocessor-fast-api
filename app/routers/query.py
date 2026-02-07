from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from app.services.rag_chain import generate_answer

router = APIRouter()


class QueryRequest(BaseModel):
    query: str
    title: str
    chat_room: str
    username: str


class SourceChunk(BaseModel):
    title: str | None = None
    source_file: str | None = None
    page: int | None = None
    chunk_index: int
    content: str


class QueryResponse(BaseModel):
    answer: str
    sources: list[SourceChunk]


@router.post("/query", response_model=QueryResponse)
def query_rag(request: QueryRequest):
    try:
        answer, sources = generate_answer(
            query=request.query,
            title=request.title,
            chat_room=request.chat_room,
            username=request.username
        )

        """
            가독성을 보완하기 위해 SourceChunk를 별도로 생성하여
            dictionary unpacking을 통해 클라이언트에 prettier 하게 전달합니다.
        """
        source_chunks = [SourceChunk(**source) for source in sources]

        return QueryResponse(answer=answer, sources=source_chunks)
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to generate response: {str(e)}")
