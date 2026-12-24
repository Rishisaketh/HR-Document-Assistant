
import requests
import json

# Ollama configuration
OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL_NAME = "qwen2.5:3b"


# Extract structured employee information using Ollama
def extract_employee_information(document_text):

    prompt = f"""
    Extract employee information from the following document.

    Return only valid JSON with these fields:
    {{
        "employee_name": "",
        "email": "",
        "phone": "",
        "designation": "",
        "qualification": "",
        "experience": ""
    }}

    If information is unavailable, use an empty string.
    Do not guess missing information.

    Document:
    {document_text}
    """

    try:
        response = requests.post(
            OLLAMA_URL,
            json={
                "model": MODEL_NAME,
                "prompt": prompt,
                "stream": False,
                "format": "json"
            },
            timeout=180
        )

        response.raise_for_status()

        # Parse Ollama response, supporting single-line and multiple-line JSON
        response_data = []

        for line in response.text.splitlines():
            if line.strip():
                response_data.append(json.loads(line))

        # Combine generated text from response chunks
        generated_text = "".join(
            item.get("response", "")
            for item in response_data
        )

        if not generated_text:
            raise ValueError("Ollama returned an empty response.")

        # Convert AI generated JSON into a Python dictionary
        employee_info = json.loads(generated_text)

        # Ensure all expected fields are present
        required_fields = [
            "employee_name",
            "email",
            "phone",
            "designation",
            "qualification",
            "experience"
        ]

        for field in required_fields:
            employee_info.setdefault(field, "")

        return employee_info

    except requests.exceptions.RequestException as error:
        raise RuntimeError(f"Ollama API error: {error}") from error

    except json.JSONDecodeError as error:
        raise ValueError(
            f"Invalid JSON received from Ollama: {error}"
        ) from error
