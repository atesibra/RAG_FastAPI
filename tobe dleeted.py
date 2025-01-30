import os
import numpy as np
import fitz
import spacy
import tiktoken
from sentence_transformers import SentenceTransformer


class SemanticChunker:
    def __init__(self, model_name='all-MiniLM-L6-v2'):
        # Sentence transformer for embeddings
        self.embedding_model = SentenceTransformer(model_name)

        # NLP model for linguistic chunking
        try:
            self.nlp = spacy.load('en_core_web_sm')
        except:
            print("Install spacy model with: python -m spacy download en_core_web_sm")

    def semantic_chunking(self, text, max_chunk_size=300, similarity_threshold=0.66):
        """
        Advanced semantic chunking using embedding similarity
        """
        # Ensure text is a string
        if not isinstance(text, str):
            text = str(text)

        # Tokenize text into sentences
        sentences = [sent.text.strip() for sent in self.nlp(text).sents if sent.text.strip()]

        # Compute embeddings for sentences
        embeddings = self.embedding_model.encode(sentences)

        chunks = []
        current_chunk = []
        current_chunk_embedding = None

        for i, (sentence, embedding) in enumerate(zip(sentences, embeddings)):
            if not current_chunk:
                current_chunk.append(sentence)
                current_chunk_embedding = embedding
                continue

            # Compute cosine similarity
            similarity = np.dot(current_chunk_embedding, embedding) / (
                    np.linalg.norm(current_chunk_embedding) * np.linalg.norm(embedding)
            )

            # Join or create new chunk based on semantic similarity and size
            chunk_text = ' '.join(current_chunk)
            if (similarity > similarity_threshold and
                    len(chunk_text) + len(sentence) <= max_chunk_size):
                current_chunk.append(sentence)
                # Update chunk embedding (weighted average)
                current_chunk_embedding = np.mean([current_chunk_embedding, embedding], axis=0)
            else:
                chunks.append(' '.join(current_chunk))
                current_chunk = [sentence]
                current_chunk_embedding = embedding

        if current_chunk:
            chunks.append(' '.join(current_chunk))

        # Debug print chunks
        print("--- Semantic Chunks ---")
        for idx, chunk in enumerate(chunks, 1):
            print(f"Chunk {idx} (Length: {len(chunk)}):")
            print(chunk)
            print("---")

        return chunks


def extract_text_from_pdfs_in_directory(directory_path):
    chunker = SemanticChunker()
    all_texts = {}
    total_text = ""

    for filename in os.listdir(directory_path):
        if filename.endswith(".pdf"):
            pdf_path = os.path.join(directory_path, filename)
            with fitz.open(pdf_path) as pdf:
                document_text = ''.join([page.get_text() for page in pdf])

                # Print extracted text for each PDF
                print(f"\n--- Text from {filename} ---")
                print(document_text)
                print("--- End of Text ---\n")

                # Store text in total_text and create chunks
                total_text += document_text + "\n"
                print(f"Processing file: {filename}")
                chunks = chunker.semantic_chunking(document_text)

                for chunk_idx, chunk in enumerate(chunks):
                    chunk_id = f"{filename}_chunk_{chunk_idx}"
                    all_texts[chunk_id] = chunk

    return all_texts


# Test function
# def test_semantic_chunking(sample_text):
#     chunker = SemanticChunker()
#     chunks = chunker.semantic_chunking(sample_text)
#     return chunks


# Main execution
if __name__ == "__main__":
    # Sample text for testing
    sample_text = """Your sample text goes here.
    Make sure it's long enough to demonstrate multiple chunks.
    The text should cover different topics or have varied sentences
    to show how semantic chunking works."""

    # Test with sample text
    # test_semantic_chunking(sample_text)

    # Extract and process PDFs
    extracted_texts = extract_text_from_pdfs_in_directory("PDFs")


# import os
# import numpy as np
# import fitz
# import spacy
# import tiktoken
# from sentence_transformers import SentenceTransformer
#
#
# class SemanticChunker:
#     def __init__(self, model_name='all-MiniLM-L6-v2'):
#         self.embedding_model = SentenceTransformer(model_name)
#         try:
#             self.nlp = spacy.load('en_core_web_sm')
#         except:
#             print("Install spacy model with: python -m spacy download en_core_web_sm")
#
#     def semantic_chunking(self, text, max_chunk_size=300,
#                           similarity_threshold=0.6,
#                           overlap_percentage=0.1):
#         """
#         Semantic chunking with controllable overlap
#
#         Args:
#             text (str): Input text
#             max_chunk_size (int): Maximum chunk size
#             similarity_threshold (float): Semantic similarity threshold
#             overlap_percentage (float): Percentage of previous chunk to retain
#
#         Returns:
#             list: Semantically meaningful chunks with controlled overlap
#         """
#         # Ensure text is a string
#         if not isinstance(text, str):
#             text = str(text)
#
#         # Tokenize text into sentences
#         sentences = [sent.text.strip() for sent in self.nlp(text).sents if sent.text.strip()]
#
#         # Compute embeddings for sentences
#         embeddings = self.embedding_model.encode(sentences)
#
#         chunks = []
#         current_chunk = []
#         current_chunk_embedding = None
#
#         for i, (sentence, embedding) in enumerate(zip(sentences, embeddings)):
#             if not current_chunk:
#                 current_chunk.append(sentence)
#                 current_chunk_embedding = embedding
#                 continue
#
#             # Compute cosine similarity
#             similarity = np.dot(current_chunk_embedding, embedding) / (
#                     np.linalg.norm(current_chunk_embedding) * np.linalg.norm(embedding)
#             )
#
#             # Join or create new chunk based on semantic similarity and size
#             chunk_text = ' '.join(current_chunk)
#             if (similarity > similarity_threshold and
#                     len(chunk_text) + len(sentence) <= max_chunk_size):
#                 current_chunk.append(sentence)
#                 # Update chunk embedding (weighted average)
#                 current_chunk_embedding = np.mean([current_chunk_embedding, embedding], axis=0)
#             else:
#                 # Handle overlap
#                 if chunks:
#                     # Calculate overlap size
#                     overlap_size = int(len(current_chunk) * overlap_percentage)
#                     overlapped_sentences = current_chunk[-overlap_size:]
#
#                     # Add current chunk to list of chunks
#                     chunks.append(' '.join(current_chunk))
#
#                     # Start new chunk with overlapped sentences
#                     current_chunk = overlapped_sentences + [sentence]
#                     current_chunk_embedding = self.embedding_model.encode(current_chunk)[-1]
#                 else:
#                     # First chunk scenario
#                     chunks.append(' '.join(current_chunk))
#                     current_chunk = [sentence]
#                     current_chunk_embedding = embedding
#
#         # Add final chunk
#         if current_chunk:
#             chunks.append(' '.join(current_chunk))
#
#         # Debug print chunks
#         print("--- Semantic Chunks with Overlap ---")
#         for idx, chunk in enumerate(chunks, 1):
#             print(f"Chunk {idx} (Length: {len(chunk)}):")
#             print(chunk)
#             print("---")
#
#         return chunks
#
#
# # Rest of the code remains the same as in previous implementation
# def extract_text_from_pdfs_in_directory(directory_path):
#     chunker = SemanticChunker()
#     all_texts = {}
#
#     for filename in os.listdir(directory_path):
#         if filename.endswith(".pdf"):
#             pdf_path = os.path.join(directory_path, filename)
#             with fitz.open(pdf_path) as pdf:
#                 document_text = ''.join([page.get_text() for page in pdf])
#
#                 # Print extracted text for each PDF
#                 print(f"\n--- Text from {filename} ---")
#                 print(document_text)
#                 print("--- End of Text ---\n")
#
#                 print(f"Processing file: {filename}")
#                 chunks = chunker.semantic_chunking(document_text)
#
#                 for chunk_idx, chunk in enumerate(chunks):
#                     chunk_id = f"{filename}_chunk_{chunk_idx}"
#                     all_texts[chunk_id] = chunk
#
#     return all_texts
#
#
# # Main execution
# if __name__ == "__main__":
#     extracted_texts = extract_text_from_pdfs_in_directory("PDFs")