import streamlit as st
from langchain.schema import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import FAISS
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate
from langchain.chains import create_retrieval_chain
from dotenv import load_dotenv
import os
import PyPDF2
from docx import Document as DocxDocument
from bs4 import BeautifulSoup
import pandas as pd

# Load environment variables from .env file
load_dotenv()

def extract_text_from_pdf(file):
    reader = PyPDF2.PdfReader(file)
    text = ""
    for page in reader.pages:
        text += page.extract_text()
    return text

def extract_text_from_docx(file):
    doc = DocxDocument(file)
    text = "\n".join([para.text for para in doc.paragraphs])
    return text

def extract_text_from_html(file):
    soup = BeautifulSoup(file, "html.parser")
    text = soup.get_text(separator="\n")
    return text

def extract_text_from_csv(file):
    df = pd.read_csv(file)
    return df.to_json(orient="records")  # Convert CSV to JSON

def extract_text_from_xlsx(file):
    df = pd.read_excel(file)
    return df.to_json(orient="records")  # Convert XLSX to JSON

def load_and_prepare_data(document_text):
    # Initialize the text splitter
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100)
    
    # Wrap the string in a Document object and split
    doc = Document(page_content=document_text)
    document_chunks = text_splitter.split_documents([doc])
    
    # Embed documents
    embedding = OpenAIEmbeddings()
    vector_store_faiss = FAISS.from_documents(document_chunks, embedding)
    
    return vector_store_faiss

# Streamlit UI
st.title('Information Query System')

uploaded_file = st.file_uploader("Choose a file", type=["txt", "pdf", "docx", "html", "csv", "xlsx"])

if uploaded_file is not None:
    # Determine file type and extract content
    if uploaded_file.type == "text/plain":
        document_text = str(uploaded_file.read(), 'utf-8')
        is_structured = False  # Plain text files are not structured
    elif uploaded_file.type == "application/pdf":
        document_text = extract_text_from_pdf(uploaded_file)
        is_structured = False  # PDF files are not structured
    elif uploaded_file.type == "application/vnd.openxmlformats-officedocument.wordprocessingml.document":
        document_text = extract_text_from_docx(uploaded_file)
        is_structured = False  # DOCX files are not structured
    elif uploaded_file.type == "text/html":
        document_text = extract_text_from_html(uploaded_file)
        is_structured = False  # HTML files are not structured
    elif uploaded_file.type == "text/csv":
        document_text = extract_text_from_csv(uploaded_file)
        is_structured = True  # CSV files are structured
    elif uploaded_file.type in ["application/vnd.ms-excel", "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"]:
        document_text = extract_text_from_xlsx(uploaded_file)
        is_structured = True  # XLSX files are structured
    else:
        st.error("Unsupported file type.")
        st.stop()

    query = st.text_input("Enter your query:")

    if st.button('Get Answer'):
        if is_structured:
            # For structured data (CSV, XLSX), pass the JSON directly to the LLM
            context = document_text  # JSON string
            
            # Wrap the JSON string in a Document object
            context_document = Document(page_content=context)
            
            # Prepare the LLM and invoke it directly
            llm = ChatOpenAI(model="gpt-4")
            prompt = ChatPromptTemplate.from_template(
                """
                Answer the following question based only on the provided context:
                <context>
                {context}
                </context>
                Question: {input}
                """
            )
            
            # Create a document chain and invoke it directly
            document_chain = create_stuff_documents_chain(llm, prompt)
            response = document_chain.invoke({"input": query, "context": [context_document]})
            
            # For structured data, response is a string
            answer = response if isinstance(response, str) else response.get('answer', 'No answer found.')
        
        else:
            # For unstructured data, process the text with chunking and embeddings
            vector_store_faiss = load_and_prepare_data(document_text)
            result = vector_store_faiss.similarity_search(query, top_k=3)
            context = " ".join([doc.page_content for doc in result])

            # Prepare the LLM and the retrieval chain
            llm = ChatOpenAI(model="gpt-4")
            prompt = ChatPromptTemplate.from_template(
                """
                Answer the following question based only on the provided context:
                <context>
                {context}
                </context>
                Question: {input}
                """
            )

            document_chain = create_stuff_documents_chain(llm, prompt)
            retriever = vector_store_faiss.as_retriever()
            retrieval_chain = create_retrieval_chain(retriever, document_chain)

            response = retrieval_chain.invoke({"input": query, "context": context})
            
            # For unstructured data, response is a dictionary
            answer = response.get('answer', 'No answer found.')

        st.write('Answer:', answer)