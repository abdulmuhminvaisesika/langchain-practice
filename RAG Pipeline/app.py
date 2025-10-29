from fastapi import FastAPI, Request
from pydantic import BaseModel
from pipeline import RAGPipeline

app = FastAPI()
pipeline = RAGPipeline(folder_path= r"C:\Users\abdul.muhmin\Al&ML\langchain practice\RAG Pipeline\pdf")

class QueryRequest(BaseModel):
    query: str

@app.post("/query")
async def query_route(request: QueryRequest):
    answer = pipeline.answer_query(request.query)
    return {"answer": answer}
