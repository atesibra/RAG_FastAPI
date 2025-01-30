# from fastapi import FastAPI, HTTPException
# from pydantic import BaseModel
# import ollama
# import chromadb
# import re
# import os
# import fitz
# import pandas as pd
#
# app = FastAPI()
#
# # Initialize ChromaDB and collections
# #collection = None
#
# def chunk_text_with_overlap(text, chunk_size=200, overlap_size=60):
#
#
#     #This here is to be modified for
#     # better comprehension of semantic meaning of PDFs and CSVs. Different chunking methods will be applied and tested
#
#     chunks = []
#     start = 0
#
#     while start < len(text):
#         end = start + chunk_size
#         chunk = text[start:end]
#         chunks.append(chunk)
#         start = end - overlap_size
#
#     return chunks
#
# def extract_text_from_pdfs_in_directory(directory_path, chunk_size=300, overlap_size=60):
#     all_texts = {}
#     unwanted_pattern = (
#         r"(TASNİF DIŞI\s*TÜBİTAK - BİLGEM - YTE\s*ÜTS PROJESİ\s*KULLANICI KILAVUZU\s*TASNİF DIŞI\s*"
#         r"Rev\. No: \d+\s*Tarih: \d{2}\.\d{2}\.\d{4}\s*UTS-PRJ-KullaniciKilavuzu\s*\d+)"
#     )
#
#     for filename in os.listdir(directory_path):
#         if filename.endswith(".pdf"):
#             pdf_path = os.path.join(directory_path, filename)
#             document_text = ""
#             with fitz.open(pdf_path) as pdf:
#                 for page in pdf:
#                     text = page.get_text()
#                     cleaned_text = re.sub(unwanted_pattern, '', text, flags=re.MULTILINE)
#                     document_text += cleaned_text
#
#             chunks = chunk_text_with_overlap(document_text, chunk_size, overlap_size)
#
#             for chunk_idx, chunk in enumerate(chunks):
#                 chunk_id = f"{filename}_chunk_{chunk_idx}"
#                 all_texts[chunk_id] = chunk
#
#     return all_texts
#
#
#
#
# def initialize_chromadb():
#     global collection
#     client = chromadb.Client()
#     collection = client.create_collection(name="my_VectorDatabase")
#
# def add_embeddings_to_collection(collection, texts):
#     for doc_id, document_text in texts.items():
#         response = ollama.embeddings(model="mxbai-embed-large", prompt=document_text)
#         embedding = response["embedding"]
#
#         collection.add(
#             ids=[doc_id],#unique id
#             embeddings=[embedding],
#             documents=[document_text]
#         )
#
# def add_faqs_to_chromadb(collection, csv_file):
#     faq_data = pd.read_csv(csv_file)
#     texts = {}
#     for idx, row in faq_data.iterrows():
#         instruction = row['instruction']
#         output = row['output']
#         doc = f"Instruction: {instruction}\nOutput: {output}"  # Combine instruction and output
#         doc_id = f"faq_{idx}"  # Create a unique ID for each FAQ
#         texts[doc_id] = doc
#
#     add_embeddings_to_collection(collection, texts)
#
# def generate_response(user_query, collection):
#     query_embedding = ollama.embeddings(prompt=user_query, model="mxbai-embed-large")
#     results = collection.query(query_embeddings=[query_embedding["embedding"]], n_results=3)#user must decide n result
#
#     if results['documents']:
#         data = " ".join([doc[0] for doc in results['documents']])
#         output = ollama.generate(model="llama3",
#                                  prompt=f"""Sen bir yardımcı dijital asistansın. Kullanıcılar sana isteklerini belirtecek ve sen de onlara en doğru cevabı sağlamaya çalışacaksın.
#     Kullanıcının isteğini {user_query}, doğru bir biçimde, sadece buradaki bilgileri {data} baz alarak, herhangi bir bilgi kendinden eklemeden, tamamen "Türkçe"
#     dilinde cevapla.""")
#         return output['response']
#     else:
#         return "Üzgünüm, bu konuda yardımcı olamıyorum."
#
# @app.on_event("startup")
# async def load_data():
#     # Load data into ChromaDB on startup
#     pdf_directory = "PDFs"
#     csv_file = 'UTSwithFAQ.csv'
#     initialize_chromadb()
#
#     pdf_texts = extract_text_from_pdfs_in_directory(pdf_directory)
#     add_embeddings_to_collection(collection, pdf_texts)
#     add_faqs_to_chromadb(collection, csv_file)
#
# class QueryRequest(BaseModel):
#     user_query: str
#
# @app.post("/query/")
# async def query_service(request: QueryRequest):
#     user_query = request.user_query
#     try:
#         response = generate_response(user_query, collection)
#         return {"response": response}
#     except Exception as e:
#         raise HTTPException(status_code=500, detail=str(e))
# #uvicorn app:app --host 0.0.0.0 --port 8000


from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import ollama
import chromadb
import re
import os
import fitz
import pandas as pd
import spacy

app = FastAPI()

# Load spaCy model for sentence splitting
nlp = spacy.load("en_core_web_sm")

# Initialize ChromaDB and collections
collection = None


def chunk_text_semantically(text, max_chunk_size=300, overlap_size=60):
    """
    Chunk text semantically by splitting into paragraphs and sentences.
    """
    chunks = []
    doc = nlp(text)
    current_chunk = ""

    for sent in doc.sents:
        if len(current_chunk) + len(sent.text) <= max_chunk_size:
            current_chunk += " " + sent.text
        else:
            chunks.append(current_chunk.strip())
            current_chunk = sent.text

    if current_chunk:
        chunks.append(current_chunk.strip())

    # Add overlap between chunks
    if overlap_size > 0:
        for i in range(1, len(chunks)):
            overlap = chunks[i - 1][-overlap_size:]
            chunks[i] = overlap + " " + chunks[i]

    return chunks


def extract_text_from_pdfs_in_directory(directory_path, max_chunk_size=700, overlap_size=60):
    all_texts = {}
    unwanted_pattern = (
        r"(TASNİF DIŞI\s*TÜBİTAK - BİLGEM - YTE\s*ÜTS PROJESİ\s*KULLANICI KILAVUZU\s*TASNİF DIŞI\s*"
        r"Rev\. No: \d+\s*Tarih: \d{2}\.\d{2}\.\d{4}\s*UTS-PRJ-KullaniciKilavuzu\s*\d+)"
    )

    for filename in os.listdir(directory_path):
        if filename.endswith(".pdf"):
            pdf_path = os.path.join(directory_path, filename)
            document_text = ""
            with fitz.open(pdf_path) as pdf:
                for page in pdf:
                    text = page.get_text()
                    cleaned_text = re.sub(unwanted_pattern, '', text, flags=re.MULTILINE)
                    document_text += cleaned_text

            chunks = chunk_text_semantically(document_text, max_chunk_size, overlap_size)

            for chunk_idx, chunk in enumerate(chunks):
                chunk_id = f"{filename}_chunk_{chunk_idx}"
                all_texts[chunk_id] = chunk

    return all_texts


def initialize_chromadb():
    global collection
    client = chromadb.Client()
    collection = client.create_collection(name="my_VectorDatabase")


def add_embeddings_to_collection(collection, texts):
    for doc_id, document_text in texts.items():
        response = ollama.embeddings(model="mxbai-embed-large", prompt=document_text)
        embedding = response["embedding"]

        collection.add(
            ids=[doc_id],  # unique id
            embeddings=[embedding],
            documents=[document_text]
        )


def add_faqs_to_chromadb(collection, csv_file):
    faq_data = pd.read_csv(csv_file)
    texts = {}
    for idx, row in faq_data.iterrows():
        instruction = row['instruction']
        output = row['output']
        doc = f"Instruction: {instruction}\nOutput: {output}"  # Combine instruction and output
        doc_id = f"faq_{idx}"  # Create a unique ID for each FAQ
        texts[doc_id] = doc

    add_embeddings_to_collection(collection, texts)


def generate_response(user_query, collection):
    query_embedding = ollama.embeddings(prompt=user_query, model="mxbai-embed-large")
    results = collection.query(query_embeddings=[query_embedding["embedding"]],
                               n_results=3)  # user must decide n result

    if results['documents']:
        data = " ".join([doc[0] for doc in results['documents']])
        output = ollama.generate(model="llama3",
                                 prompt=f"""Sen bir yardımcı dijital asistansın. Kullanıcılar sana isteklerini belirtecek ve sen de onlara en doğru cevabı sağlamaya çalışacaksın.
    Kullanıcının isteğini {user_query}, doğru bir biçimde, sadece buradaki bilgileri {data} baz alarak, herhangi bir bilgi kendinden eklemeden, tamamen "Türkçe"
    dilinde cevapla.""")
        return output['response']
    else:
        return "Üzgünüm, bu konuda yardımcı olamıyorum."


@app.on_event("startup")
async def load_data():
    # Load data into ChromaDB on startup
    pdf_directory = "PDFs"
    csv_file = 'UTSwithFAQ.csv'
    initialize_chromadb()

    pdf_texts = extract_text_from_pdfs_in_directory(pdf_directory)
    add_embeddings_to_collection(collection, pdf_texts)
    add_faqs_to_chromadb(collection, csv_file)


class QueryRequest(BaseModel):
    user_query: str


@app.post("/query/")
async def query_service(request: QueryRequest):
    user_query = request.user_query
    try:
        response = generate_response(user_query, collection)
        return {"response": response}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# uvicorn app:app --host 0.0.0.0 --port 8000