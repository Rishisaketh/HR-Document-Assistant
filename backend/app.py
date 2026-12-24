
from flask import Flask, jsonify, request
from flask_cors import CORS
import requests
import os

from werkzeug.utils import secure_filename

from document_processor import extract_document_text
from information_extractor import extract_employee_information
from document_chunker import split_text_into_chunks
from embedding_generator import generate_embeddings
from vector_database import store_document_chunks
from rag_engine import generate_rag_answer


app = Flask(__name__)
CORS(app)


# Ollama configuration
OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL_NAME = "qwen2.5:3b"


# Configure upload folder
BASE_DIR = os.path.dirname(os.path.dirname(__file__))
UPLOAD_FOLDER = os.path.join(BASE_DIR, "documents")

ALLOWED_EXTENSIONS = {"pdf", "docx"}

os.makedirs(UPLOAD_FOLDER, exist_ok=True)

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER


# Validate document extension
def allowed_file(filename):
    return (
        "." in filename
        and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS
    )


# Health check
@app.route("/", methods=["GET"])
def home():
    return jsonify({
        "message": "HR Document Assistant API is running",
        "status": "Success"
    })


# General AI chat
@app.route("/chat", methods=["POST"])
def chat():

    data = request.get_json(silent=True) or {}
    question = data.get("question", "").strip()

    if not question:
        return jsonify({"error": "Question is required"}), 400

    try:
        response = requests.post(
            OLLAMA_URL,
            json={
                "model": MODEL_NAME,
                "prompt": question,
                "stream": False
            },
            timeout=180
        )

        response.raise_for_status()

        result = response.json()

        return jsonify({
            "question": question,
            "answer": result.get("response", "").strip()
        }), 200

    except requests.exceptions.ConnectionError:
        return jsonify({
            "error": "Unable to connect to Ollama. Check whether Ollama is running."
        }), 503

    except requests.exceptions.RequestException as error:
        return jsonify({"error": str(error)}), 500


# Upload and process HR documents
@app.route("/upload", methods=["POST"])
def upload_document():

    if "file" not in request.files:
        return jsonify({"error": "No file provided"}), 400

    file = request.files["file"]

    if file.filename == "":
        return jsonify({"error": "No file selected"}), 400

    if not allowed_file(file.filename):
        return jsonify({
            "error": "Only PDF and DOCX files are supported"
        }), 400

    file_path = None

    try:
        filename = secure_filename(file.filename)

        file_path = os.path.join(
            app.config["UPLOAD_FOLDER"],
            filename
        )

        # Save uploaded document
        file.save(file_path)

        # Extract document text
        extracted_text = extract_document_text(file_path)

        if not extracted_text.strip():
            os.remove(file_path)
            return jsonify({
                "error": "No readable text found in the document"
            }), 400

        # Extract employee information
        employee_info = extract_employee_information(extracted_text)

        # Split document into chunks
        chunks = split_text_into_chunks(
            extracted_text,
            chunk_size=500,
            overlap=50
        )

        if not chunks:
            return jsonify({
                "error": "Unable to create document chunks"
            }), 400

        # Generate embeddings
        embeddings = generate_embeddings(chunks)

        # Store document chunks in ChromaDB
        document_id = store_document_chunks(
            chunks,
            embeddings,
            filename
        )

        return jsonify({
            "message": "Document uploaded and processed successfully",
            "document_id": document_id,
            "filename": filename,
            "employee_information": employee_info,
            "total_chunks": len(chunks)
        }), 200

    except requests.exceptions.RequestException as error:
        return jsonify({
            "error": f"Ollama API error: {str(error)}"
        }), 503

    except Exception as error:
        return jsonify({
            "error": str(error)
        }), 500


# RAG-based HR document question answering
@app.route("/ask", methods=["POST"])
def ask_question():

    data = request.get_json(silent=True) or {}

    question = data.get("question", "").strip()

    if not question:
        return jsonify({
            "error": "Question is required"
        }), 400

    try:
        answer = generate_rag_answer(question)

        return jsonify({
            "question": question,
            "answer": answer
        }), 200

    except requests.exceptions.RequestException as error:
        return jsonify({
            "error": f"Ollama API error: {str(error)}"
        }), 503

    except Exception as error:
        return jsonify({
            "error": str(error)
        }), 500


if __name__ == "__main__":
    app.run(debug=True, port=5000)
