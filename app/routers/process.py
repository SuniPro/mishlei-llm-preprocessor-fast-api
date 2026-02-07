from fastapi import APIRouter, HTTPException
from app.schemas.request_schema import ProcessRequest
from app.services.document_loader import load_and_chunk_all_pdfs
from app.services.embedder import embed_chunks
from app.services.elastic_client import index_chunks

router = APIRouter()


@router.post("/process")
def process_documents(req: ProcessRequest):
    try:
        chunks = load_and_chunk_all_pdfs(
            title=req.title,
            chat_room=req.chat_room,
            username=req.username
        )
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to load and chunk PDFs: {str(e)}")

    try:
        embedded_chunks = embed_chunks(chunks)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to embed chunks: {str(e)}")

    metadata = {
        "title": req.title,
        "chat_room": req.chat_room,
        "username": req.username,
    }

    not_blank_title = req.title.replace(' ', '')
    index_name = f"{not_blank_title}-{req.chat_room}-{req.username}"

    try:
        index_chunks(index_name=index_name, embedded_chunks=embedded_chunks, metadata=metadata)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to index chunks: {str(e)}")

    return {
        "message": f"{len(embedded_chunks)} chunks indexed.",
        "files": list({doc.metadata['source_file'] for doc, _ in embedded_chunks})
    }
