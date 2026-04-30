# test_stream.py
import asyncio
from pathlib import Path
from llama_index.core import Settings
from llama_index.llms.ollama import Ollama

Settings.llm = Ollama(model="llama3.2:latest", request_timeout=300.0)


async def stream_llm_to_file(prompt: str, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        f.write("")

    # IMPORTANT: await astream_complete to get the async generator
    resp_gen = await Settings.llm.astream_complete(prompt)

    async for chunk in resp_gen:
        text = chunk.delta or ""
        if not text:
            continue
        print(repr(text))  # debug
        with output_path.open("a", encoding="utf-8") as f:
            f.write(text)


async def main():
    prompt = "Write a short explanation of what C++ is, in simple language."
    out = Path("output/test_stream.md")
    await stream_llm_to_file(prompt, out)
    print("Done. File at:", out)


if __name__ == "__main__":
    asyncio.run(main())
