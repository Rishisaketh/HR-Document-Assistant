
import requests

from embedding_generator import generate_embeddings
from vector_database import search_similar_chunks


# Ollama configuration
OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL_NAME = "qwen2.5:3b"


def generate_rag_answer(question):

    if not question or not question.strip():
        raise ValueError("Please enter a question.")

    # Generate embedding for the user's question
    query_embedding = generate_embeddings([question])[0]

    # Retrieve relevant document chunks
    results = search_similar_chunks(
        query_embedding,
        top_k=5
    )

    retrieved_chunks = results.get("documents", [[]])[0]
    metadata_results = results.get("metadatas", [[]])[0]

    if not retrieved_chunks:
        return {
            "answer": "I couldn't find relevant information in the uploaded documents.",
            "sources": []
        }

    # Prepare document context and source information
    context_parts = []
    sources = []

    for index, chunk in enumerate(retrieved_chunks):

        metadata = (
            metadata_results[index]
            if index < len(metadata_results)
            else {}
        )

        filename = metadata.get("filename", "Unknown document")
        document_id = metadata.get("document_id", "")

        context_parts.append(
            f"""
Source Document: {filename}
Document ID: {document_id}
Content:
{chunk}
"""
        )

        source = {
            "filename": filename,
            "document_id": document_id
        }

        if source not in sources:
            sources.append(source)

    context = "\n\n".join(context_parts)

    # RAG prompt
    prompt = f"""
You are an AI-powered HR Document Assistant.

Answer the user's question using only the retrieved HR document context.

Instructions:

1. Answer only using the provided document information.
2. Do not invent employee details or qualifications.
3. Do not assume missing information.
4. Do not mix information belonging to different employees.
5. Use source document names when explaining your answer.
6. If information is unavailable, clearly say it was not found.
7. If documents contain conflicting information, mention the conflict.
8. For experience questions, report explicitly stated total experience
   when available. Do not add employment periods to an already stated total.
9. If calculating experience is requested, use only available dates.
10. Do not guess missing dates or employment periods.
11. Keep answers clear and professional.

Retrieved HR Document Context:

{context}

User Question:

{question}

Answer:
"""

    try:

        response = requests.post(
            OLLAMA_URL,
            json={
                "model": MODEL_NAME,
                "prompt": prompt,
                "stream": False
            },
            timeout=180
        )

        response.raise_for_status()

        answer = response.json().get("response", "").strip()

        if not answer:
            answer = "The AI model returned an empty response."

        return {
            "answer": answer,
            "sources": sources
        }

    except requests.exceptions.ConnectionError as error:
        raise RuntimeError(
            "Unable to connect to Ollama. Check whether Ollama is running."
        ) from error

    except requests.exceptions.RequestException as error:
        raise RuntimeError(
            f"Ollama API error: {error}"
        ) from error
