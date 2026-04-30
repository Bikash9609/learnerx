from dataclasses import dataclass
from typing import List, Literal
from llama_index.core import Document, Settings, StorageContext, PromptTemplate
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


class ParsedKeyword(BaseModel):
    language: str
    queries: List[str]


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# Llama global LLM settings
Settings.llm = Ollama(model="qwen3.5:2b", request_timeout=300.0)
Settings.embed_model = OllamaEmbedding(model_name="nomic-embed-text")

# Chromdb client
persist_dir = str(Path(__name__).resolve() / "chroma_db")
chroma_client = chromadb.PersistentClient(path=persist_dir)
lang_coll = chroma_client.get_or_create_collection(name="lang_docs")

# Wrap with Llama_index
lang_vec_store = ChromaVectorStore(
    chroma_collection=lang_coll,
)
storage_context = StorageContext.from_defaults(vector_store=lang_vec_store)

search_sem = asyncio.Semaphore(2)
scrape_sem = asyncio.Semaphore(2)

ddgs = DDGS()


async def query_web(keyword: str):
    async with search_sem:
        results = await asyncio.to_thread(
            ddgs.text,
            keyword,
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


async def get_docs(keyword: str, initial_info: ParsedKeyword):
    web_results = await query_web(keyword)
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
                    },
                )
            )
    return docs


async def parse_input(user_query: str):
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
    return await Settings.llm.astructured_predict(ParsedKeyword, PromptTemplate(prompt))


async def run_pipeline(user_query: str):
    logger.info(f"Running pipeline for user query: {user_query}")
    parsed_query = await parse_input(user_query)
    print(parsed_query)


asyncio.run(run_pipeline("C++"))
