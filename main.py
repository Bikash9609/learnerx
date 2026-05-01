from dataclasses import dataclass
from typing import List, Literal
from llama_index.core import (
    Document,
    Settings,
    StorageContext,
    PromptTemplate,
    VectorStoreIndex,
)
from llama_index.llms.ollama import Ollama
from llama_index.embeddings.ollama import OllamaEmbedding
import chromadb
from pathlib import Path
from llama_index.vector_stores.chroma import ChromaVectorStore
from ddgs import DDGS
import asyncio
from pydantic import BaseModel
import trafilatura
import logging


class ParsedQuery(BaseModel):
    language: str
    queries: List[str]


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


AVAILABLE_MODELS = {
    "qwen2.5:0.5b": "qwen3.5:2b",
    "llama3.2:3b": "llama3.2:latest",
    "gemma3:4B": "gemma3:4B",
    "gemma3:1b": "gemma3:1b",
    "functiongemma:latest": "functiongemma:latest",
    "qwen3:8b": "qwen3:8b",
    "deepseek-r1:7b": "deepseek-r1:7b",
    "olmo-3:7b-think": "olmo-3:7b-think",
    "deepseek-r1:8b": "deepseek-r1:8b",
    "nomic-embed-text:latest": "nomic-embed-text:latest",
    "granite4:3b": "granite4:3b",
    "llama3.2:latest": "llama3.2:latest",
}


# Llama global LLM settings
Settings.llm = Ollama(
    model=AVAILABLE_MODELS["llama3.2:latest"],
    request_timeout=300.0,
    additional_kwargs={"num_ctx": 2048, "num_predict": 256},
)
Settings.embed_model = OllamaEmbedding(
    model_name=AVAILABLE_MODELS["nomic-embed-text:latest"]
)

# Chromdb client
persist_dir = str(Path(__name__).resolve() / "chroma_db")
chroma_client = chromadb.PersistentClient(path=persist_dir)
lang_coll = chroma_client.get_or_create_collection(name="lang_docs")

# Wrap with Llama_index
lang_vec_store = ChromaVectorStore(
    chroma_collection=lang_coll,
)
storage_context = StorageContext.from_defaults(vector_store=lang_vec_store)
index = VectorStoreIndex.from_vector_store(vector_store=lang_vec_store)

search_sem = asyncio.Semaphore(2)
scrape_sem = asyncio.Semaphore(2)

ddgs = DDGS()


async def query_web(Query: str):
    async with search_sem:
        results = await asyncio.to_thread(
            ddgs.text,
            Query,
            region="us-en",
            safesearch="on",
            timelimit="3d",
            max_results=10,
        )
        return results


async def get_web_content(url: str):

    async with scrape_sem:
        content = await asyncio.to_thread(trafilatura.fetch_url, url)
        if not content:
            return None
        return trafilatura.extract(content)


async def get_docs(Query: str, initial_info: ParsedQuery):
    web_results = await query_web(Query)
    if not web_results:
        return []

    urls = [r["href"] for r in web_results if r["href"]]
    if not urls:
        return []

    docs: List[Document] = []
    for url in urls:
        content = await get_web_content(url)
        if content:
            docs.append(
                Document(
                    text=content,
                    metadata={
                        "language": initial_info.language,
                        "stage": initial_info.stage,
                        "source_url": url,
                    },
                )
            )
    return docs


async def retrieve_docs(Query: str, initial_info: ParsedQuery):
    docs = await get_docs(Query, initial_info)
    if not docs:
        return []

    for doc in docs:
        index.insert(doc)

    retriever = index.as_retriever(similarity_top_k=5)
    nodes = retriever.retrieve(Query)
    return nodes


async def parse_input(user_query: str) -> ParsedQuery:
    prompt = f"""
            Parse this user request into JSON.
            User query: {user_query}
            Rules:
                Generate 8 high quality web search queries as JSON array.
                Queries should cover:
                - fundamentals
                - syntax
                - core concepts
                - tooling
                - intermediate topics
                - advanced topics
                - best practices
                - projects/interview prep
            
            Return:
            - language (string)
            - queries (string[])
            """
    return await Settings.llm.astructured_predict(ParsedQuery, PromptTemplate(prompt))


async def generate_roadmap(lang: str):
    return


async def run_pipeline(user_query: str):
    logger.info(f"Running pipeline for user query: {user_query}")
    parsed_query = await parse_input(user_query)
    logger.info(f"Parsed query: {parsed_query}")

    all_nodes = [
        node
        for query in parsed_query.queries
        for node in await retrieve_docs(query, parsed_query)
    ]


asyncio.run(run_pipeline("C++"))
