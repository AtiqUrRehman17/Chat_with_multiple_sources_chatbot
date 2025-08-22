import os
from dotenv import load_dotenv
from fastapi import FastAPI, UploadFile, File, Form, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from fastapi.middleware.cors import CORSMiddleware

from langchain_community.vectorstores import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_community.document_loaders import TextLoader, PyPDFLoader, UnstructuredWordDocumentLoader
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.prompts import ChatPromptTemplate

# Load env
load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")

# FastAPI app
app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount static + templates
app.mount("/static", StaticFiles(directory="static"), name="static")
templates = Jinja2Templates(directory="templates")

# Models
embedding_model = GoogleGenerativeAIEmbeddings(
    model="models/gemini-embedding-001", google_api_key=api_key
)
llm = ChatGoogleGenerativeAI(model="gemini-1.5-flash", api_key=api_key)

# Storage
DB_DIR = "MY_DB"
vector_store = None
retriever = None
rag_chain = None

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

# ---------------------------
# File Loader
# ---------------------------
def load_file(file_path):
    ext = os.path.splitext(file_path)[1].lower()
    if ext == ".pdf":
        return PyPDFLoader(file_path).load()
    elif ext == ".txt":
        return TextLoader(file_path).load()
    elif ext in [".docx", ".doc"]:
        return UnstructuredWordDocumentLoader(file_path).load()
    else:
        raise ValueError(f"Unsupported file type: {ext}")

# ---------------------------
# Routes
# ---------------------------

@app.get("/", response_class=HTMLResponse)
async def serve_home(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})


@app.post("/upload/")
async def upload_files(files: list[UploadFile] = File(...)):
    global vector_store, retriever, rag_chain

    all_docs = []
    for file in files:
        file_path = f"uploaded_{file.filename}"
        with open(file_path, "wb") as f:
            f.write(await file.read())
        # Load and split file
        docs = load_file(file_path)
        all_docs.extend(docs)

    # Split documents into chunks
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    split_docs = splitter.split_documents(all_docs)

    # Create / Update VectorStore
    vector_store = Chroma.from_documents(
        documents=split_docs,
        embedding=embedding_model,
        persist_directory=DB_DIR,
        collection_name="Sample"
    )
    retriever = vector_store.as_retriever(search_kwargs={'k': 5})

    rag_chain = (
        {"context": retriever, "query": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )

    return {"status": "success", "message": f"{len(files)} files uploaded and processed."}


@app.post("/chat/")
async def chat(query: str = Form(...)):
    global rag_chain
    if not rag_chain:
        return JSONResponse({"answer": "Please upload a file first."})

    result = rag_chain.invoke(query)
    return {"answer": result}
