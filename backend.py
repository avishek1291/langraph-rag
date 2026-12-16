from langgraph.graph import START, END, StateGraph
from langgraph.graph.message import Annotated, add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.checkpoint.sqlite import SqliteSaver

import sqlite3
import tempfile
import os
from typing import Annotated, Any, Dict, Optional, TypedDict
import requests
from dotenv import load_dotenv
from pathlib import Path
from langchain_groq import ChatGroq
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.tools import tool
from langchain_core.messages import BaseMessage, SystemMessage
from langchain_community.tools import DuckDuckGoSearchRun
from langgraph.checkpoint.sqlite import SqliteSaver


_THREAD_RETRIVERS: Dict[str, Any] = {}
_THREAD_METADATA: Dict[str, Any] = {}

#Define Model
load_dotenv(Path(__file__).resolve().with_name(".env"))
embeddings = HuggingFaceEmbeddings(model="sentence-transformers/all-MiniLM-L6-v2")

def get_model():
    model = ChatGroq(model="openai/gpt-oss-120b")

    return model

# Rag implementation as a tool
# load the document





def _get_retriever(thread_id: str):
    """fetch the retriver from a thread if available"""
    if thread_id and thread_id in _THREAD_RETRIVERS:
        return _THREAD_RETRIVERS[thread_id]
    return None

# Tools
@tool
def rag_tool(query: str, thread_id: Optional[str]= None) -> dict:
    """
    Retrieve relevant information from the uploaded PDF for this chat thread.
    Always include the thread_id when calling this tool.
    """
    retriever = _get_retriever(thread_id=thread_id)
    if retriever is None:
        return {
            "error": "No document indexed for this chat. Upload a PDF first.",
            "query": query,
        }
    result = retriever.invoke(query)
    context = [doc.page_context for doc in result]
    metadata = [doc.metadata for doc in result]
    return {
        "query": query,
        "context": context,
        "metadata": metadata,
        "source_file": _THREAD_METADATA.get(str(thread_id), {}).get("filename"),
    }
@tool
def search_tool(query):
    """use this tool to search for web query"""
    search = DuckDuckGoSearchRun(region="us-en")
    return search.invoke(query)



@tool
def get_stock_prices(symbol: str)-> dict:
    """Fetch latest stock price for a given symbol (e.g. 'AAPL', 'TSLA')
    using the Alpha Vantage API key from the environment.
    """
    api_key = os.getenv("ALPHAVANTAGE_API_KEY")
    if not api_key:
        raise ValueError("Set ALPHAVANTAGE_API_KEY in the project .env file.")
    url = (
            "https://www.alphavantage.co/query"
            f"?function=GLOBAL_QUOTE&symbol={symbol}&apikey={api_key}"
        )
    r = requests.get(url)
    return r.json()

tools = [ search_tool, rag_tool, get_stock_prices]
llm_with_tools = get_model().bind_tools(tools)

# Chat State

class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]

# Nodes

def chat_node(state: ChatState, config=None):
    """Llm node that may answer or request a tool call"""
    if config and isinstance(config, dict):
        thread_id = config.get("configurable", {}).get("thread_id")

    system_message = SystemMessage(content=(
            "You are a helpful assistant. For questions about the uploaded PDF, call "
            "the `rag_tool` and include the thread_id "
            f"`{thread_id}`. You can also use the web search, stock price, and "
            "calculator tools when helpful. If no document is available, ask the user "
            "to upload a PDF."
        ))
    messages = [system_message, *state['messages']]
    response = llm_with_tools.invoke(messages, config=config)
    return {"messages": [response]}

tool_node = ToolNode(tools)


# checkpointer

conn  = sqlite3.connect(database='rag-langraph', check_same_thread=False)
checkpointer = SqliteSaver(conn=conn)


# Graph

graph  = StateGraph(ChatState)
graph.add_node("chat_node", chat_node)
graph.add_node("tools", tool_node)

graph.add_edge(START, "chat_node")
graph.add_conditional_edges("chat_node", tools_condition)
graph.add_edge("tools", "chat_node")
chatbot = graph.compile(checkpointer=checkpointer)

# helpers

def retrieve_all_threads():
    all_threads = set()
    for checkpoint in checkpointer.list(None):
        all_threads.add(checkpoint.config['configurable']['thread_id'])
    return list(all_threads)

def thread_has_document(thread_id: str) -> bool:
    return str(thread_id) in _THREAD_RETRIVERS


def thread_document_metadata(thread_id: str) -> dict:
    return _THREAD_METADATA.get(str(thread_id), {})




# ingest file on upload

def ingest_file(file_bytes: bytes, thread_id: str, filename: Optional[str]=None)-> dict:
    """
     Build a FAISS retriver for the uploaded PDF and return a summary
    """
    if not file_bytes:
        raise ValueError("no bytes received for ingestion")
    with tempfile.NamedTemporaryFile(delete=False, suffix='.pdf') as temp_file:
        temp_file.write(file_bytes)
        temp_path = temp_file.name
    try:
        loader  = PyPDFLoader(temp_path)
        document  = loader.load()
        document = [doc for doc in document if doc.page_content and doc.page_content.strip()]
        if not document:
            raise ValueError(
                "No readable text was found in the PDF. "
                "The PDF may be scanned or image-only and require OCR."
            )
        splitter = RecursiveCharacterTextSplitter(chunk_size = 1000, chunk_overlap= 200, separators=["\n\n", "\n", " ", ""])
        chunks = splitter.split_documents(document)
        if not chunks:
            raise ValueError("The PDF did not produce any text chunks.")

        vector_store = FAISS.from_documents(chunks, embedding=embeddings)

        retriver = vector_store.as_retriever(search_type="similarity", search_kwargs={"k": 4})
        _THREAD_RETRIVERS[str(thread_id)]=retriver
        _THREAD_METADATA[str(thread_id)] = {
            "filename": filename or os.path.basename(temp_path),
            "documents": len(document),
            "chunks": len(chunks),
        }
        return {
                "filename": filename or os.path.basename(temp_path),
                "documents": len(document),
                "chunks": len(chunks),
            }
    finally:
        # The FAISS store keeps copies of the text, so the temp file is safe to remove.
        try:
            os.remove(temp_path)
        except OSError:
            pass
