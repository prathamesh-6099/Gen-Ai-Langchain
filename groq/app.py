import streamlit as st
import os
from langchain_groq import ChatGroq
from langchain_community.document_loaders import WebBaseLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate
from langchain.chains import create_retrieval_chain
from langchain_community.vectorstores import FAISS
import time
from datetime import datetime

from dotenv import load_dotenv
load_dotenv()

# Page configuration
st.set_page_config(
    page_title="AI Document Assistant",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for modern UI
st.markdown("""
<style>
    /* Global styles */
    .main {
        background: linear-gradient(135deg, #0f0f23 0%, #1a1a2e 50%, #16213e 100%);
    }
    
    .sidebar {
        background: linear-gradient(180deg, #1a1a2e 0%, #16213e 100%);
    }
    
    /* Main header */
    .main-header {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 3rem 2rem;
        border-radius: 25px;
        margin-bottom: 2.5rem;
        text-align: center;
        color: white;
        box-shadow: 0 20px 40px rgba(102, 126, 234, 0.3);
        position: relative;
        overflow: hidden;
    }
    
    .main-header::before {
        content: '';
        position: absolute;
        top: 0;
        left: 0;
        right: 0;
        bottom: 0;
        background: url('data:image/svg+xml,<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100"><defs><pattern id="grain" width="100" height="100" patternUnits="userSpaceOnUse"><circle cx="25" cy="25" r="1" fill="white" opacity="0.1"/><circle cx="75" cy="75" r="1" fill="white" opacity="0.1"/><circle cx="50" cy="10" r="0.5" fill="white" opacity="0.1"/></pattern></defs><rect width="100" height="100" fill="url(%23grain)"/></svg>');
        opacity: 0.3;
    }
    
    .main-header h1 {
        font-size: 3rem;
        font-weight: 800;
        margin-bottom: 1rem;
        text-shadow: 0 2px 10px rgba(0,0,0,0.3);
    }
    
    .main-header p {
        font-size: 1.2rem;
        opacity: 0.95;
        margin-bottom: 0.5rem;
    }
    
    .main-header .developer {
        font-size: 1rem;
        opacity: 0.9;
        margin-top: 1rem;
        font-weight: 600;
    }
    
    /* Stats cards */
    .stats-container {
        background: rgba(255, 255, 255, 0.05);
        border-radius: 20px;
        padding: 2rem;
        margin-bottom: 2rem;
        backdrop-filter: blur(10px);
        border: 1px solid rgba(255, 255, 255, 0.1);
    }
    
    .stats-card {
        background: linear-gradient(135deg, rgba(255, 255, 255, 0.1) 0%, rgba(255, 255, 255, 0.05) 100%);
        padding: 2rem 1.5rem;
        border-radius: 20px;
        border: 1px solid rgba(255, 255, 255, 0.1);
        backdrop-filter: blur(10px);
        margin: 0.5rem;
        text-align: center;
        transition: all 0.4s ease;
        position: relative;
        overflow: hidden;
    }
    
    .stats-card::before {
        content: '';
        position: absolute;
        top: 0;
        left: -100%;
        width: 100%;
        height: 100%;
        background: linear-gradient(90deg, transparent, rgba(255, 255, 255, 0.1), transparent);
        transition: left 0.5s ease;
    }
    
    .stats-card:hover::before {
        left: 100%;
    }
    
    .stats-card:hover {
        transform: translateY(-8px) scale(1.02);
        box-shadow: 0 20px 40px rgba(0, 0, 0, 0.3);
        border-color: rgba(102, 126, 234, 0.5);
    }
    
    .stats-card h4 {
        color: #a8b2d1;
        font-size: 0.9rem;
        margin-bottom: 1rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 1px;
    }
    
    .stats-card h2 {
        color: #ffffff;
        font-size: 2.5rem;
        margin: 0;
        font-weight: 800;
        text-shadow: 0 2px 10px rgba(0,0,0,0.3);
    }
    
    /* Sidebar styling */
    .sidebar-section {
        background: linear-gradient(135deg, rgba(102, 126, 234, 0.1) 0%, rgba(118, 75, 162, 0.1) 100%);
        padding: 2rem;
        border-radius: 20px;
        margin: 1.5rem 0;
        border: 1px solid rgba(255, 255, 255, 0.1);
        backdrop-filter: blur(10px);
        color: white;
    }
    
    .sidebar-section h3 {
        color: #ffffff;
        margin-bottom: 1rem;
        font-weight: 700;
        font-size: 1.3rem;
    }
    
    .sidebar-section p {
        color: #a8b2d1;
        margin: 0.5rem 0;
        font-size: 0.95rem;
    }
    
    /* Input container */
    .input-container {
        background: rgba(255, 255, 255, 0.05);
        padding: 2.5rem;
        border-radius: 25px;
        border: 1px solid rgba(255, 255, 255, 0.1);
        margin: 2rem 0;
        backdrop-filter: blur(10px);
        box-shadow: 0 10px 30px rgba(0, 0, 0, 0.2);
    }
    
    /* Chat messages */
    .user-message {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 1.5rem;
        border-radius: 25px 25px 25px 8px;
        margin: 1.5rem 0;
        max-width: 70%;
        margin-left: auto;
        box-shadow: 0 10px 30px rgba(102, 126, 234, 0.3);
        position: relative;
    }
    
    .user-message::after {
        content: '';
        position: absolute;
        right: -10px;
        top: 20px;
        width: 0;
        height: 0;
        border: 10px solid transparent;
        border-left-color: #764ba2;
    }
    
    .ai-message {
        background: rgba(255, 255, 255, 0.1);
        color: #ffffff;
        padding: 1.5rem;
        border-radius: 25px 25px 8px 25px;
        margin: 1.5rem 0;
        max-width: 70%;
        border: 1px solid rgba(255, 255, 255, 0.1);
        backdrop-filter: blur(10px);
        position: relative;
    }
    
    .ai-message::before {
        content: '';
        position: absolute;
        left: -10px;
        top: 20px;
        width: 0;
        height: 0;
        border: 10px solid transparent;
        border-right-color: rgba(255, 255, 255, 0.1);
    }
    
    /* Buttons */
    .stButton > button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        border-radius: 50px;
        padding: 1rem 3rem;
        font-weight: 700;
        font-size: 1.1rem;
        transition: all 0.4s ease;
        box-shadow: 0 10px 30px rgba(102, 126, 234, 0.3);
        text-transform: uppercase;
        letter-spacing: 1px;
    }
    
    .stButton > button:hover {
        transform: translateY(-5px);
        box-shadow: 0 20px 40px rgba(102, 126, 234, 0.4);
    }
    
    /* Document chunks */
    .document-chunk {
        background: rgba(255, 255, 255, 0.05);
        padding: 1.5rem;
        border-radius: 15px;
        margin: 1rem 0;
        border-left: 5px solid #667eea;
        backdrop-filter: blur(10px);
        border: 1px solid rgba(255, 255, 255, 0.1);
    }
    
    /* Form elements */
    .stSelectbox > div > div {
        border-radius: 15px;
        border: 1px solid rgba(255, 255, 255, 0.2);
        background: rgba(255, 255, 255, 0.05);
        backdrop-filter: blur(10px);
    }
    
    .stTextInput > div > div > input {
        border-radius: 15px;
        border: 1px solid rgba(255, 255, 255, 0.2);
        background: rgba(255, 255, 255, 0.05);
        color: white;
        backdrop-filter: blur(10px);
    }
    
    .stSlider > div > div > div > div {
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
    }
    
    /* Section headers */
    .section-header {
        color: #ffffff;
        font-size: 1.8rem;
        font-weight: 700;
        margin: 2rem 0 1rem 0;
        text-align: center;
        text-shadow: 0 2px 10px rgba(0,0,0,0.3);
    }
    
    /* Footer */
    .footer {
        background: rgba(255, 255, 255, 0.05);
        padding: 2rem;
        border-radius: 20px;
        margin-top: 3rem;
        text-align: center;
        backdrop-filter: blur(10px);
        border: 1px solid rgba(255, 255, 255, 0.1);
    }
    
    .footer p {
        color: #a8b2d1;
        margin: 0.5rem 0;
    }
    
    .footer .developer {
        color: #ffffff;
        font-weight: 700;
        font-size: 1.1rem;
    }
</style>
""", unsafe_allow_html=True)

# Simple wrapper to make SentenceTransformer compatible with FAISS
class SentenceTransformerWrapper:
    def __init__(self, model_name):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(model_name)
    
    def __call__(self, texts):
        # Make the wrapper callable like a function
        if isinstance(texts, str):
            return self.embed_query(texts)
        else:
            return self.embed_documents(texts)
    
    def embed_documents(self, texts):
        embeddings = self.model.encode(texts)
        return embeddings.tolist()
    
    def embed_query(self, text):
        embedding = self.model.encode([text])
        return embedding[0].tolist()

# Sidebar
with st.sidebar:
    st.markdown("""
    <div class="sidebar-section">
        <h3 style="color: #2c3e50; margin-bottom: 0.5rem;">🤖 AI Document Assistant</h3>
        <p style="color: #6c757d; margin: 0; font-size: 0.9rem;">Powered by Groq & LangChain</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Model selection
    st.markdown("### 🚀 Model Configuration")
    selected_model = st.selectbox(
        "Choose Model:",
        ["llama3-8b-8192", "llama3-70b-8192", "gemma2-9b-it"],
        index=0,
        help="Select the AI model for processing your questions"
    )
    
    # Document source
    st.markdown("### 📚 Document Source")
    doc_url = st.text_input(
        "Document URL:",
        value="https://docs.smith.langchain.com/",
        help="Enter the URL of the document you want to analyze"
    )
    
    # Chunk settings
    st.markdown("### ⚙️ Processing Settings")
    chunk_size = st.slider("Chunk Size:", 500, 2000, 1000, 100, help="Size of text chunks for processing")
    chunk_overlap = st.slider("Chunk Overlap:", 100, 500, 200, 50, help="Overlap between chunks for better context")
    
    # Initialize button
    if st.button("🔄 Reinitialize System", type="primary", use_container_width=True):
        st.session_state.initialized = False
        st.rerun()
    
    # Add some spacing
    st.markdown("<br><br>", unsafe_allow_html=True)
    
    # Version info
    st.markdown("""
    <div class="sidebar-section" style="text-align: center;">
        <p style="color: #6c757d; font-size: 0.8rem; margin: 0;">Version 1.0.0</p>
        <p style="color: #6c757d; font-size: 0.8rem; margin: 0;">Built by <strong>Pratham</strong> ❤️</p>
    </div>
    """, unsafe_allow_html=True)

# Main content
st.markdown("""
<div class="main-header">
    <h1>🤖 AI Document Assistant</h1>
    <p>Ask questions about your documents and get intelligent answers powered by AI</p>
</div>
""", unsafe_allow_html=True)

## load the Groq API key
try:
    groq_api_key = os.environ['GROQ_API_KEY']
except KeyError:
    st.error("❌ GROQ_API_KEY not found in environment variables. Please set it in your .env file.")
    st.stop()

# Initialize session state
if "initialized" not in st.session_state:
    st.session_state.initialized = False
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "doc_url" not in st.session_state:
    st.session_state.doc_url = doc_url

# Check if we need to reinitialize (URL changed or not initialized)
if (not st.session_state.initialized or 
    st.session_state.doc_url != doc_url):
    st.session_state.initialized = False
    st.session_state.doc_url = doc_url

# Initialize system
if not st.session_state.initialized:
    with st.spinner("🔄 Initializing AI system..."):
        try:
            # Use sentence-transformers wrapper for embeddings
            st.session_state.embeddings = SentenceTransformerWrapper('all-MiniLM-L6-v2')
            
            # Load documents
            st.session_state.loader = WebBaseLoader(doc_url)
            st.session_state.docs = st.session_state.loader.load()
            
            # Split documents
            st.session_state.text_splitter = RecursiveCharacterTextSplitter(
                chunk_size=chunk_size, 
                chunk_overlap=chunk_overlap
            )
            st.session_state.final_documents = st.session_state.text_splitter.split_documents(
                st.session_state.docs[:50]
            )
            
            # Create vector store
            st.session_state.vectors = FAISS.from_documents(
                st.session_state.final_documents, 
                st.session_state.embeddings
            )
            
            st.session_state.initialized = True
            st.success("✅ AI system initialized successfully!")
            
        except Exception as e:
            st.error(f"❌ Error initializing system: {str(e)}")
            st.stop()

# Display stats
if st.session_state.initialized:
    st.markdown('<h2 class="section-header">📊 System Overview</h2>', unsafe_allow_html=True)
    
    # Create a container for better alignment
    with st.container():
        st.markdown('<div class="stats-container">', unsafe_allow_html=True)
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.markdown("""
            <div class="stats-card">
                <h4>📄 Documents Loaded</h4>
                <h2>{}</h2>
            </div>
            """.format(len(st.session_state.docs)), unsafe_allow_html=True)
        
        with col2:
            st.markdown("""
            <div class="stats-card">
                <h4>🔍 Chunks Created</h4>
                <h2>{}</h2>
            </div>
            """.format(len(st.session_state.final_documents)), unsafe_allow_html=True)
        
        with col3:
            st.markdown("""
            <div class="stats-card">
                <h4>🤖 AI Model</h4>
                <h2 style="font-size: 1.5rem;">{}</h2>
            </div>
            """.format(selected_model), unsafe_allow_html=True)
        
        with col4:
            st.markdown("""
            <div class="stats-card">
                <h4>⚡ System Status</h4>
                <h2 style="color: #28a745;">🟢 Ready</h2>
            </div>
            """.format(), unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

# Chat interface
if st.session_state.initialized:
    st.markdown('<h2 class="section-header">💬 Ask Your Question</h2>', unsafe_allow_html=True)
    
    # Input container
    with st.container():
        st.markdown('<div class="input-container">', unsafe_allow_html=True)
        
        # Clean input field with no label
        user_input = st.text_input(
            "",  # Empty label
            placeholder="e.g., What is prompt engineering?",
            key="user_input",
            label_visibility="collapsed"
        )
        
        # Button centered below input
        col1, col2, col3 = st.columns([1, 1, 1])
        with col2:
            if st.button("🚀 Ask AI", type="primary", use_container_width=True):
                if user_input:
                    # Add to chat history
                    st.session_state.chat_history.append({
                        "role": "user",
                        "content": user_input,
                        "timestamp": datetime.now()
                    })
                    
                    # Process the question
                    with st.spinner("🤔 AI is thinking..."):
                        try:
                            llm = ChatGroq(
                                groq_api_key=groq_api_key,
                                model_name=selected_model
                            )
                            
                            prompt = ChatPromptTemplate.from_template("""
                            You are a helpful AI assistant. Answer the user's question based on the provided context only.
                            If the context doesn't contain enough information, say so clearly.
                            
                            Context: {context}
                            
                            Question: {input}
                            
                            Please provide a clear, accurate, and helpful response based on the context.
                            """)
                            
                            document_chain = create_stuff_documents_chain(llm, prompt)
                            retriever = st.session_state.vectors.as_retriever()
                            retrieval_chain = create_retrieval_chain(retriever, document_chain)
                            
                            start_time = time.time()
                            response = retrieval_chain.invoke({"input": user_input})
                            response_time = time.time() - start_time
                            
                            # Add AI response to chat history
                            st.session_state.chat_history.append({
                                "role": "assistant",
                                "content": response['answer'],
                                "context": response["context"],
                                "response_time": response_time,
                                "timestamp": datetime.now()
                            })
                            
                            st.rerun()
                            
                        except Exception as e:
                            st.error(f"❌ Error processing question: {str(e)}")
        
        st.markdown('</div>', unsafe_allow_html=True)
    
    # Display chat history
    if st.session_state.chat_history:
        st.markdown('<h2 class="section-header">📝 Conversation History</h2>', unsafe_allow_html=True)
        
        for i, message in enumerate(st.session_state.chat_history):
            if message["role"] == "user":
                st.markdown(f"""
                <div class="user-message">
                    <strong>You:</strong> {message["content"]}
                    <br><small>{message["timestamp"].strftime("%H:%M:%S")}</small>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="ai-message">
                    <strong>🤖 AI Assistant:</strong> {message["content"]}
                    <br><small>Response time: {message.get("response_time", 0):.2f}s | {message["timestamp"].strftime("%H:%M:%S")}</small>
                </div>
                """, unsafe_allow_html=True)
                
                # Show context documents
                if "context" in message and message["context"]:
                    with st.expander(f"📚 View {len(message['context'])} relevant document chunks"):
                        for j, doc in enumerate(message["context"]):
                            st.markdown(f"""
                            <div class="document-chunk">
                                <strong>Chunk {j+1}:</strong><br>
                                {doc.page_content[:300]}{'...' if len(doc.page_content) > 300 else ''}
                            </div>
                            """, unsafe_allow_html=True)

# Footer
st.markdown("---")
st.markdown("""
<div class="footer">
    <p>🤖 AI Document Assistant | Powered by Groq & LangChain | Built with Streamlit</p>
    <p class="developer">Developed by <strong>Pratham</strong> 🚀</p>
</div>
""", unsafe_allow_html=True)
    