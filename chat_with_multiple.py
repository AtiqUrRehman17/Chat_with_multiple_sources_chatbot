import os
from dotenv import load_dotenv
from langchain_community.vectorstores import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_community.document_loaders import TextLoader, PyPDFLoader, UnstructuredWordDocumentLoader
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.prompts import ChatPromptTemplate

# Load API key
load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")

# Initialize the model using the API key explicitly
model = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001", google_api_key = api_key)
# Chat model
llm = ChatGoogleGenerativeAI(model='gemini-1.5-flash',api_key=api_key)

# 🔹 File loader function
def load_file(file_path):
    ext = os.path.splitext(file_path)[1].lower()
    if ext == ".pdf":
        return PyPDFLoader(file_path).load()
    elif ext == ".txt":
        return TextLoader(file_path).load()
    elif ext in [".docx", ".doc"]:   # ✅ fixed condition
        return UnstructuredWordDocumentLoader(file_path).load()
    else:
        raise ValueError(f"Unsupported file type: {ext}")

# Example files
files = [
    "NIPS-2017-attention-is-all-you-need-Paper.pdf",
    "pakistan.txt",
    "kpk.docx"
]

# Load documents
docs = []
for file in files:
    docs.extend(load_file(file))

# Split
splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
split_docs = splitter.split_documents(docs)

# Vector store
vector_store = Chroma.from_documents(
    documents=split_docs,
    embedding=model,
    persist_directory="MY_DB",
    collection_name="Sample"
)

retriever = vector_store.as_retriever(search_kwargs={'k': 5})

# Prompt template
template = """You are a helpful assistant. 
Answer the user's query based on the uploaded files.
If the answer is not found in the documents, just say: I DON'T KNOW.

Context:
{context}

Question:
{query}
"""

prompt = ChatPromptTemplate.from_template(template)

# RAG chain
rag_chain = (
    {"context": retriever, "query": RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser()
)

# Run query
query = "who was the muslim leader of pakistan"
result = rag_chain.invoke(query)
print(result)