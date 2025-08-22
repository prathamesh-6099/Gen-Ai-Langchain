from flask import Flask, render_template, request
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_groq import ChatGroq
import os
from dotenv import load_dotenv

load_dotenv()

os.environ["GROQ_API_KEY"] = os.getenv("GROQ_API_KEY")
os.environ["LANGCHAIN_TRACING_V2"] = "true"
os.environ["LANGCHAIN_API_KEY"] = os.getenv("LANGCHAIN_API_KEY")

prompt = ChatPromptTemplate.from_messages(
    [
        ("system", "You are a helpful assistant. Please response to the user queries"),
        ("user", "Question:{question}")
    ]
)

model = ChatGroq(model="llama-3.1-8b-instant", temperature=0)
chain = prompt | model | StrOutputParser()

app = Flask(__name__)


@app.get("/")
def index():
    return render_template("index.html", response=None)


@app.post("/ask")
def ask():
    question = request.form.get("question", "").strip()
    response_text = None
    if question:
        response_text = chain.invoke({"question": question})
    return render_template("index.html", response=response_text, question=question)


if __name__ == "__main__":
    app.run(debug=True)


