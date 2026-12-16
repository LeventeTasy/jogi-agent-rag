import os
import re
import time
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel
from typing import List

# Setup
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CHROMA_PATH = os.path.abspath(os.path.join(BASE_DIR, "../chroma_db"))
DATA_PATH = os.path.abspath(os.path.join(BASE_DIR, "../pdf"))
RETRIEVAL_K = 5

class LegalChunk(BaseModel):
    source: str
    law: str
    page: str
    article: str
    raw_text: str
    distance: float | None = None
    distance_origin: str | None = None

def load_documents():
    document_loader = PyPDFDirectoryLoader(DATA_PATH)
    return document_loader.load()


def detect_law_name(source_path: str) -> str:
    filename = os.path.basename(source_path).replace(".pdf", "")

    if filename == "1995_CXVII_SZJA_TVK":
        return "SZJA törvény"
    if filename == "2013_V_PTK":
        return "Polgári Törvénykönyv (Ptk.)"
    if filename == "edutax_mt2026_web":
        return "Munka Törvénykönyve (Mt.)"
    if filename == "GDPR_2016":
        return "GDPR rendelet"
    if filename == "2012_C_BTK":
        return "Büntető Törvénykönyv (Btk.)"

    return filename


def detect_section_type(section_id: str) -> str:
    section_id = section_id.strip()
    if "cikk" in section_id.lower():
        return "cikk"
    if "§" in section_id:
        return "paragrafus"
    return "egyéb"


def clean_id_text(text: str) -> str:
    return (
        text.replace(" ", "")
        .replace(".", "")
        .replace("(", "")
        .replace(")", "")
        .replace("§", "§")
    )


# Darabolás
def split_documents(documents: list[Document]):
    """
    Egy chunk = egy jogi egység.
    GDPR: cikk / preambulum
    Ptk., Mt., SZJA: § vagy cikk
    """
    all_chunks = []

    docs_by_source = {}
    for doc in documents:
        source = doc.metadata.get("source", "unknown")
        docs_by_source.setdefault(source, []).append(doc)

    section_pattern = re.compile(
        r'(?m)^\s*(\d+(?::\d+)?(?:/[A-Z])?\.\s*(?:§|[Cc]ikk))\s*'
    )

    for source, pages in docs_by_source.items():
        pages.sort(key=lambda x: x.metadata.get("page", 0))
        full_text = "\n".join([p.page_content for p in pages])

        matches = list(section_pattern.finditer(full_text))

        if not matches:
            law_name = detect_law_name(source)
            all_chunks.append(
                Document(
                    page_content=full_text.strip(),
                    metadata={
                        "source": source,
                        "law": law_name,
                        "section_type": "ismeretlen",
                        "section_id": "ismeretlen",
                        "page": "multiple",
                        "chunk_number": 0
                    },
                )
            )
            continue

        chunk_number = 0

        for i, match in enumerate(matches):
            section_id = match.group(1).strip()
            start = match.end()
            end = matches[i + 1].start() if i + 1 < len(matches) else len(full_text)
            body = full_text[start:end].strip()

            if not body:
                continue

            section_type = detect_section_type(section_id)
            law_name = detect_law_name(source)

            chunk = Document(
                page_content=f"{section_id}\n{body}",
                metadata={
                    "source": source,
                    "law": law_name,
                    "section_type": section_type,
                    "section_id": section_id,
                    "page": "multiple",
                    "chunk_number": chunk_number
                },
            )
            all_chunks.append(chunk)
            chunk_number += 1

    return all_chunks


# Embedding
def get_embedding_function():
    load_dotenv()
    api_key = os.getenv("GOOGLE_API_KEY")
    return GoogleGenerativeAIEmbeddings(
        model="models/gemini-embedding-001",
        api_key=api_key
    )


# Buildibg ChromaDB
def add_chroma(chunks: list[Document]):
    db = Chroma(
        persist_directory=CHROMA_PATH,
        embedding_function=get_embedding_function()
    )

    existing_items = db.get(include=[])
    existing_ids = set(existing_items["ids"])
    print(f"Jelenlegi dokumentumok száma a DB-ben: {len(existing_ids)}")

    new_chunks = []

    for idx, chunk in enumerate(chunks):
        source = chunk.metadata.get("source", "ismeretlen")
        law = chunk.metadata.get("law", "ismeretlen_törvény")
        section_type = chunk.metadata.get("section_type", "ismeretlen")
        section_id = chunk.metadata.get("section_id", "ismeretlen")

        clean_source = os.path.basename(source).replace(".pdf", "")
        clean_law = clean_id_text(law)
        clean_section_id = clean_id_text(section_id)
        chunk_number = chunk.metadata.get("chunk_number", idx)

        chunk_id = f"{clean_source}:{clean_law}:{section_type}:{clean_section_id}:{idx}:{chunk_number}"
        chunk.metadata["id"] = chunk_id

        if chunk_id not in existing_ids:
            new_chunks.append(chunk)

    if len(new_chunks) == 0:
        print("Minden friss, nincs mit tölteni!")
        return

    print(f"Új dokumentumok hozzáadása: {len(new_chunks)} db")

    batch_size = 100
    for i in range(0, len(new_chunks), batch_size):
        batch = new_chunks[i:i + batch_size]
        batch_ids = [chunk.metadata["id"] for chunk in batch]

        max_retries = 3
        for attempt in range(max_retries):
            try:
                db.add_documents(batch, ids=batch_ids)
                print(f"Adag elküldve: {min(i + batch_size, len(new_chunks))}/{len(new_chunks)}...")
                break
            except Exception as e:
                if attempt < max_retries - 1:
                    wait_time = 10 * (attempt + 1)
                    print(f"Hiba történt (attempt {attempt + 1})... újrapróbálom {wait_time} mp múlva...")
                    time.sleep(wait_time)
                else:
                    print(f"Végzetes hiba: {e}")
                    raise

        time.sleep(2)


def query_rag(query_text: str, db: Chroma):
    print("RAG started")
    allowed_types = ["cikk", "paragrafus"]

    results = db.similarity_search_with_score(
        query_text,
        k=RETRIEVAL_K,
        filter={"section_type": {"$in": allowed_types}}
    )

    CONTEXT_WINDOW = 2

    source_cache = {}
    expanded_chunks = {}
    source_list = []
    retrieved_distances = {}
    context_distances = {}

    for doc, score in results:
        meta = doc.metadata
        source = meta.get("source")
        chunk_number = meta.get("chunk_number")
        hit_key = (source, chunk_number)
        retrieved_distances[(source, chunk_number)] = float(score)

        source_list.append({
            "sid": meta.get("section_id", "N/A"),
            "law": meta.get("law", "Ismeretlen törvény"),
            "page": meta.get("page", "multiple"),
            "src": os.path.basename(source or "file"),
            "score": float(score)
        })

        if source is None or chunk_number is None:
            key = (source, chunk_number, doc.page_content)
            expanded_chunks[key] = doc
            continue

        if source not in source_cache:
            data = db.get(
                where={"source": source},
                include=["documents", "metadatas"])

            source_docs = []

            for content, metadata in zip(data["documents"], data["metadatas"]):
                source_docs.append({"content": content, "metadata": metadata})

            source_docs.sort(key=lambda x: x["metadata"].get("chunk_number", -1))
            source_cache[source] = source_docs

        source_docs = source_cache[source]

        current_index = next((i for i, item in enumerate(source_docs)
                if item["metadata"].get("chunk_number") == chunk_number), None)

        if current_index is None:
            key = (source, chunk_number, doc.page_content)
            expanded_chunks[key] = doc
            continue

        start_index = max(0, current_index - CONTEXT_WINDOW)
        end_index = min(len(source_docs), current_index + CONTEXT_WINDOW + 1)

        for item in source_docs[start_index:end_index]:
            metadata = item["metadata"]

            context_key = (
                metadata.get("source"),
                metadata.get("chunk_number"))

            previous_distance = context_distances.get(context_key)

            if previous_distance is None or float(score) < previous_distance:
                context_distances[context_key] = float(score)

            key = (
                metadata.get("source"),
                metadata.get("chunk_number"),
                item["content"])

            expanded_chunks[key] = item

    formatted_context = ""
    chunks = ""
    legal_chunks: list[LegalChunk] = []

    for item in expanded_chunks.values():
        if isinstance(item, Document):
            content = item.page_content
            meta = item.metadata
        else:
            content = item["content"]
            meta = item["metadata"]

        law = meta.get("law", "Ismeretlen törvény")
        sid = meta.get("section_id", "N/A")
        page = meta.get("page", "multiple")
        src = os.path.basename(meta.get("source", "file"))
        chunk_number = meta.get("chunk_number", "N/A")

        #clean_content = (content[:1500] + "... [vágva a stabilitásért]" if len(content) > 1500 else content)
        chunk_key = (meta.get("source"), meta.get("chunk_number"))

        distance = retrieved_distances.get(chunk_key)
        distance_origin = "direct" if distance is not None else None

        if distance is None:
            distance = context_distances.get(chunk_key)

            if distance is not None:
                distance_origin = "context_parent"

        chunk_id = meta.get("id") or f"{src}:{chunk_number}"
        header = (f"[Törvény: {law} | Hely: {sid} | Chunk: {chunk_number} | ChunkID: {chunk_id}| Oldal: {page} | Forrásfájl: {src} | Distance: {distance} | DistanceOrigin: {distance_origin}]")
        formatted_context += (f"{header}\n{content}\n\n---\n\n")
        chunks += (f"[Forrás: {src} | Jogszabályhely: {sid} | Chunk: {chunk_number} | ChunkID: {chunk_id} | Distance: {distance} | DistanceOrigin: {distance_origin}]\n {content}\n\n")

        legal_chunks.append(LegalChunk(source = src, law=law, page=page,article=sid,raw_text=content, distance=distance, distance_origin=distance_origin))

    return formatted_context, source_list, chunks, legal_chunks


def build_rag():
    print("Rag építése elkezdődött!")
    documents = load_documents()
    if not documents:
        print("Üres a mappa! Tegyél bele egy PDF-et!")
        return

    print(f"{len(documents)} oldal beolvasva.")

    chunks = split_documents(documents)
    print(f"{len(chunks)} szeletre vágva.")

    add_chroma(chunks)
    print("Adatbázis frissítve")

def ask_question(question: str):
    db = Chroma(
        persist_directory=CHROMA_PATH,
        embedding_function=get_embedding_function()
    )
    formatted_context, source_list, chunks, legal_chunk = query_rag(question, db)
    print(legal_chunk)

    PROMPT_TEMPLATE = """
        Te egy tűpontos jogi asszisztens vagy. KIZÁRÓLAG a megadott kontextus alapján válaszolj.

        SZABÁLYOK:
        - Csak a kontextusban szereplő információkat használd.
        - Tilos bármit kitalálni vagy feltételezni.
        - Csak olyan törvényt, cikket, paragrafust vagy preambulum bekezdést említs, ami szó szerint szerepel a kontextusban.
        - A preambulum nem azonos a cikkel vagy paragrafussal.
        - Ha a pontos hivatkozás nem állapítható meg, ezt mondd ki egyértelműen.
        - Maximum 2-3 releváns forrást említs.
        - Ha a kérdés jogokat, kötelezettségeket vagy definíciókat kér, elsődlegesen cikket vagy paragrafust használj, ne preambulumot.

        Ha nincs explicit cikk a contextben:
        - NE írj cikket
        - NE próbáld behelyettesíteni
        - csak: "nem állapítható meg"

        HA egy cikk vagy paragrafus nem szerepel szó szerint a kontextusban:
        - TILOS megemlíteni
        - TILOS számot kitalálni

        KONTEXTUS:
        {context}

        KÉRDÉS:
        {question}

        VÁLASZ FORMÁTUMA:
        - Rövid, pontos válasz
        - Ha lehet: "A [Törvény neve] [cikk/paragrafus] alapján..."
        - Ha nem biztos a pontos hivatkozás:
          "A rendelkezésre álló szöveg alapján a pontos hivatkozás nem állapítható meg, de..."
        - A végén: "Források:"
        """

    prompt_template = ChatPromptTemplate.from_template(PROMPT_TEMPLATE)
    prompt = prompt_template.format(context=formatted_context, question=question)

    llm = ChatGoogleGenerativeAI(
        model="gemini-3.1-flash-lite",
        temperature=0.2
    )

    response_text = llm.invoke(prompt)

    return response_text.content[0]["text"], chunks


def main(test_mode: bool = False):
    print("Indul a RAG építése...")

    #build_rag()

    if test_mode:
        test_questions = [
            # --- GDPR jogok (csapda: túl általános + összekeverhető cikkek) ---
            "Felsorolható-e a GDPR alapján az 'információhoz való jog' mint önálló érintetti jog, és melyik cikk szabályozza pontosan?",
            "Az adathordozhatósághoz való jog minden adatkezelési jogalap esetén érvényesül?",
            "A GDPR szerint a hozzájárulás visszavonása érinti-e a korábbi adatkezelés jogszerűségét?",

            # --- elfeledtetés (csapda: túl széles / kivételek / jogalap keverés) ---
            "Az elfeledtetéshez való jog automatikusan alkalmazandó minden adatkezelés esetén?",
            "Ha egy adatot közérdekből kezelnek, akkor kérhető-e annak törlése a GDPR szerint?",
            "A törléshez való jog és az adatkezelés korlátozása ugyanazt jelenti-e a GDPR-ban?",

            # --- hozzájárulás (csapda: definíció vs feltételek keverése) ---
            "Elég-e a GDPR szerint az, ha a felhasználó nem tiltakozik az adatkezelés ellen, hogy az hozzájárulásnak minősüljön?",
            "A GDPR szerint mindig érvénytelen a hozzájárulás, ha szolgáltatás igénybevételéhez kötik?",
            "Egy előre kipipált checkbox elfogadható hozzájárulásnak minősülhet valaha a GDPR szerint?",

            # --- Mt + GDPR keverés (csapda: rossz jogalap / túl specifikus állítások) ---
            "A munkáltató a GDPR alapján bármilyen személyes adatot kérhet a munkavállalótól, ha az a munkavégzéshez kapcsolódik?",
            "A biometrikus adatok kezelése a Munka Törvénykönyve szerint mindig megengedett a beléptető rendszerekhez?",
            "A munkavállaló hozzájárulása elegendő jogalap-e minden munkaviszonnyal kapcsolatos adatkezeléshez?",
            "A GDPR 88. cikk teljes mértékben felülírja a magyar Munka Törvénykönyv adatkezelési szabályait?"
        ]

        """
        for question in test_questions:
            print(f"\nTESZTELÉS: {question}")
            query_rag(question)
        """

    query_text = input(": ")
    while query_text != "break":

        resp, source_list = ask_question(query_text)
        print("\nVÁLASZ:")
        print(resp)
        print("-" * 50)

        query_text = input(": ")



if __name__ == "__main__":
    main()