import streamlit as st
from dotenv import load_dotenv
from langchain_community.document_loaders import UnstructuredURLLoader 
from langchain_community.vectorstores import FAISS
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain.chains import RetrievalQA
from langchain_groq import ChatGroq
import time

# Load environment variables
load_dotenv()

st.title("📈 News Research Bot for Financial Analysis")
st.subheader("Powered by Groq Llama 3 & Hugging Face")
st.write("Enter the URL of a financial news article and ask a question to get key insights.")

# Sidebar for inputs
st.sidebar.title("Inputs")
url_input = st.sidebar.text_input("Enter Article URL:")
query_input = st.sidebar.text_input("Ask a question:")
process_button = st.sidebar.button("Process and Ask")

# Caching the embedding model loading
# This function will only run ONCE, the first time the app is loaded.
@st.cache_resource
def get_embedding_model():
    st.info("Loading embedding model... (this will happen only once)")
    model_name = "sentence-transformers/all-MiniLM-L6-v2"
    embeddings = HuggingFaceEmbeddings(model_name=model_name)
    time.sleep(2) # Just to make the message visible
    return embeddings

# Caching the data loading and vector store creation
# This function will only re-run if the 'urls' list changes.
@st.cache_data
def create_vector_store(urls):
    if not urls or not urls[0]:
        return None
        
    st.info(f"Processing URL: {urls[0]}")
    # 1. Load data
    loader = UnstructuredURLLoader(urls=urls)
    data = loader.load()
    if not data:
        st.error("Could not load data from the URL.")
        return None

    # 2. Split text
    text_splitter = RecursiveCharacterTextSplitter(
        separators=['\n\n', '\n', '.', ','],
        chunk_size=1000,
        chunk_overlap=200
    )
    docs = text_splitter.split_documents(data)

    # 3. Create vector store (using the cached model)
    embeddings = get_embedding_model()
    vectorstore = FAISS.from_documents(docs, embeddings)
    st.success("URL processed and indexed successfully!")
    time.sleep(2) # To make message visible
    return vectorstore

# Main logic
if process_button:
    if url_input and query_input:
        urls = [url_input]
        
        # This will either create a new vector store or load it from cache
        vectorstore = create_vector_store(urls)
        
        if vectorstore:
            st.info("Setting up QA chain with Llama 3...")
            # Set up the LLM and QA chain
            llm = ChatGroq(model_name="llama3-8b-8192")
            
            chain = RetrievalQA.from_chain_type(
                llm=llm,
                chain_type="stuff",
                retriever=vectorstore.as_retriever()
            )
            
            st.info("Searching for the answer...")
            answer = chain.run(query_input)
            
            st.header("Answer")
            st.write(answer)
    else:
        st.warning("Please provide both a URL and a question.")