from fastapi import FastAPI

from app.routers import process, query

app = FastAPI()
app.include_router(process.router)
app.include_router(query.router)