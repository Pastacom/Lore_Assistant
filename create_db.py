import os
import re
import shutil
from pathlib import Path

import yaml
from dotenv import load_dotenv

from langchain_core.documents import Document
from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings
from langchain_text_splitters import MarkdownHeaderTextSplitter

load_dotenv()

DATA_PATHS = os.getenv("DATA_PATHS").split(",")
CHROMA_PATH = "lore_assistant/chroma_db"
WIKILINK_RE = re.compile(r"\[\[([^\]|]+)(?:\|[^\]]+)?\]\]")


def extract_frontmatter_and_body(text: str):
    if not text.startswith("---"):
        return {}, text

    parts = text.split("---", 2)
    if len(parts) < 3:
        return {}, text

    frontmatter_raw = parts[1]
    body = parts[2]

    try:
        frontmatter = yaml.safe_load(frontmatter_raw) or {}
    except yaml.YAMLError:
        frontmatter = {}

    return frontmatter, body


def extract_relations(text: str) -> list[str]:
    return list(set(WIKILINK_RE.findall(text)))


def load_markdown_documents():
    documents = []

    for data_path in DATA_PATHS:
        for path in Path(data_path).rglob("*.md"):
            raw_text = path.read_text(encoding="utf-8")

            frontmatter, body = extract_frontmatter_and_body(raw_text)

            relations = extract_relations(body)

            tags_str = ", ".join(frontmatter.get("tags", [])) or "Нет тегов"
            relations_str = ", ".join(relations) or "Нет связей"

            metadata = {
                "source": str(path),
                "title": path.stem,
                "tags": tags_str,
                "relations": relations_str,
            }

            documents.append(Document(page_content=body.strip(), metadata=metadata))

    print(f"Загружено документов: {len(documents)}")
    return documents


def split_by_headers(documents: list[Document]) -> list[Document]:
    splitter = MarkdownHeaderTextSplitter(headers_to_split_on=[("#", "h1"), ("##", "h2"),
                                                               ("###", "h3"), ("####", "h4"),
                                                               ("#####", "h5")])

    chunks: list[Document] = []

    for doc in documents:
        split_docs = splitter.split_text(doc.page_content)

        for chunk in split_docs:
            if 'Музыка' in chunk.metadata.values() or not chunk:
                continue

            content = chunk.page_content.strip()
            header_path = "#".join([
                chunk.metadata[h] for h in ["h1", "h2", "h3", "h4", "h5"]
                if h in chunk.metadata
            ])

            header_path = f"{doc.metadata["title"]}#{header_path}" if header_path else doc.metadata["title"]

            full_text = (f"# Источник: {header_path}\n# Теги: {doc.metadata["tags"]}\n"
                         f"# Связи: {doc.metadata["relations"]}\n\n{content}")

            print(full_text)
            print(doc.metadata, end='\n\n\n')

            chunks.append(Document(page_content=full_text, metadata=doc.metadata))

    print(f"Разбито на чанки: {len(chunks)}")
    return chunks


def save_to_chroma(chunks: list[Document]):
    if os.path.exists(CHROMA_PATH):
        shutil.rmtree(CHROMA_PATH)

    embeddings = OllamaEmbeddings(model="bge-m3")

    Chroma.from_documents(documents=chunks, embedding=embeddings, persist_directory=CHROMA_PATH)

    print(f"Chroma DB сохранена в {CHROMA_PATH}")


def generate_data_store():
    documents = load_markdown_documents()
    chunks = split_by_headers(documents)
    save_to_chroma(chunks)


if __name__ == "__main__":
    generate_data_store()
