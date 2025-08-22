from fastapi import FastAPI, HTTPException
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from pydantic import BaseModel
import uvicorn
import os
from dotenv import load_dotenv

load_dotenv()

# Check if GROQ API key is available
if not os.getenv("GROQ_API_KEY"):
    raise ValueError("GROQ_API_KEY not found in environment variables")

app = FastAPI(
    title="Langchain Server",
    version="1.0",
    description="A simple API Server"
)

# Initialize models
groq_model = ChatGroq(model="llama3-8b-8192")


# Request models
class TopicRequest(BaseModel):
    topic: str

@app.get("/")
def read_root():
    return {"message": "Langchain Server is running"}

@app.post("/essay")
async def generate_essay(request: TopicRequest):
    try:
        prompt = ChatPromptTemplate.from_template("Write me an essay about {topic} with 100 words")
        chain = prompt | groq_model
        response = chain.invoke({"topic": request.topic})
        return {"output": {"content": response.content}}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    uvicorn.run(app, host="localhost", port=8000)
