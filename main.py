from dotenv import load_dotenv
load_dotenv()

from langchain.vectorstores import Chroma
from langchain.indexes.vectorstore import VectorStoreIndexWrapper
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import CharacterTextSplitter
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
import streamlit as st
# import cassio
# import os

st.title("LangChain - AI Assistant")
st.header("Welcome to LangChain PDF Reader Assistant")

query = st.text_input("Enter your query: ")

# READ THE PDF

pdf = PyPDFLoader("Uni of Dundee (Final Project Selection).pdf")
load_pdf = pdf.load()

# print(load_pdf)

# chunk  the pdf
text_splitter = CharacterTextSplitter(chunk_size=1000, chunk_overlap=0)
docs = text_splitter.split_documents(load_pdf)


# print(docs[0].page_content)

embending = OpenAIEmbeddings(
    model="text-embedding-ada-002",
)

# create a vector store (chroma)
vector_store = Chroma.from_documents(
    docs, embending, persist_directory="db/chroma_store"
)  

# load the vector store 
vector_store = Chroma(persist_directory="db/chroma_store", embedding_function=embending)

# query = input("Enter your query: ")

retriever = vector_store.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 30},
)

relavant_docs = retriever.invoke(query)

message = [
   ( "system", f"""You are a helpful assistant that answers questions based on the provided documents. If you don't know the answer, just say that you don't know.
    
    {[doc.page_content for doc in relavant_docs]}
    """),
    ("human", "{query}")
]

chat_prompt = ChatPromptTemplate.from_messages(message)

chat = ChatOpenAI(
    model="gpt-3.5-turbo",
    temperature=0
)

str = StrOutputParser()

chain = chat_prompt | chat | str

response = chain.invoke({"query": query})

print(response)

btn = st.button("Ask me a question")

if btn:
    if query:
        st.write(response)
    else:
        st.write("Please enter a query")