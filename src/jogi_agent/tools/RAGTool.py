import os
from pathlib import Path
from typing import Type
from pydantic import BaseModel, Field, PrivateAttr
from crewai.tools import BaseTool
from langchain_chroma import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from rag import build_rag, query_rag


class JogiKeresoInput(BaseModel):
    """Input schema for MyCustomTool."""
    query: str = Field(..., description="A jogi kérdés vagy keresőszavak.")


class RagTool(BaseTool):
    name: str = "Jogi adatbázis"
    description: str = (
        "Használd ezt a toolt, ha a Munka Törvénykönyve, Ptk vagy GDPR kapcsán kell keresned."
    )
    args_schema: Type[BaseModel] = JogiKeresoInput
    _db: Chroma = PrivateAttr()

    def find_project_root(self):
        current = Path(__file__).resolve()

        for parent in current.parents:
            if (parent / "chroma_db").exists():
                return parent

        raise FileNotFoundError("chroma_db nem található")

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        #build_rag()

        # Elérési út, embeddings beállítása
        db_path = str(self.find_project_root() / "chroma_db")
        embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")

        # Mentés a belső _db változóba
        self._db = Chroma(
            persist_directory=db_path,
            embedding_function=embeddings
        )
        print("--- RAG Adatbázis sikeresen betöltve a memóriába! ---")
        print(f"DB PATH: {db_path}")
        print(f"DB COUNT: {self._db._collection.count()}")

    def _run(self, query: str) -> str:
        print("Tool started")
        formatted_context, source_list, chunks, legal_chunks = query_rag(query, self._db)

        return formatted_context