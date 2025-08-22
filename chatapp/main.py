from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_core.runnables import RunnableLambda
from langchain_core.runnables import RunnablePassthrough
from langchain_core.runnables import RunnablePassthrough
from langchain_groq import ChatGroq

import streamlit as st
import os
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# Get API keys with error handling
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
LANGCHAIN_API_KEY = os.getenv("LANGCHAIN_API_KEY")

# Check if required API keys are present
if not GROQ_API_KEY:
    st.error("❌ GROQ_API_KEY not found! Please add it to your .env file.")
    st.stop()

# Set environment variables
os.environ["GROQ_API_KEY"] = GROQ_API_KEY
os.environ["LANGCHAIN_TRACING_V2"] = "true"

if LANGCHAIN_API_KEY:
    os.environ["LANGCHAIN_API_KEY"] = LANGCHAIN_API_KEY

prompt = ChatPromptTemplate.from_messages(
    [
        ("system", "You are a helpful assistant. Please respond to the user queries"),
        ("user", "Question: {question}")
    ]
)

model = ChatGroq(model="llama-3.1-8b-instant", temperature=0)

chain = prompt | model | StrOutputParser()

## Streamlit framework
st.title("Chat with Groq")

# Show API key status (masked for security)
if GROQ_API_KEY:
    st.success(f"✅ GROQ API Key: {GROQ_API_KEY[:8]}...{GROQ_API_KEY[-4:]}")
else:
    st.error("❌ GROQ API Key not configured")

input_text = st.text_input("Ask me anything")

if input_text:
    try:
        response = chain.invoke({"question": input_text})
        st.write(response)
    except Exception as e:
        st.error(f"Error: {str(e)}")
        st.info("Please check your API key and internet connection.")

