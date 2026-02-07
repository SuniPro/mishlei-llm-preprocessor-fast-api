from pydantic import BaseModel


class ProcessRequest(BaseModel):
    title: str
    chat_room: str
    username: str
