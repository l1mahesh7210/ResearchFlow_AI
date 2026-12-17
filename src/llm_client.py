
import os
import json
from urllib.request import Request, urlopen
from urllib.error import URLError, HTTPError


# =========================================================
# OLLAMA CONFIGURATION
# =========================================================

OLLAMA_BASE_URL = os.getenv(
    "OLLAMA_BASE_URL",
    "http://localhost:11434"
).rstrip("/")

DEFAULT_MODEL = "qwen2.5:3b"


# =========================================================
# CHECK OLLAMA CONNECTION
# =========================================================

def check_ollama_connection():

    url = f"{OLLAMA_BASE_URL}/api/tags"

    request = Request(
        url,
        method="GET"
    )

    try:

        with urlopen(request, timeout=15) as response:

            data = json.loads(response.read().decode("utf-8"))

        models = data.get("models", [])

        print("Ollama connection successful!")
        print("Available models:")

        for model in models:
            print("-", model.get("name", "Unknown"))

        return models

    except (URLError, TimeoutError, HTTPError) as error:

        raise ConnectionError(
            f"Could not connect to Ollama: {error}"
        ) from error


# =========================================================
# GENERATE RESPONSE USING LOCAL LLM
# =========================================================

def generate_with_ollama(
    prompt,
    model=DEFAULT_MODEL,
    system=None,
    temperature=0.2,
    num_predict=512,
    timeout=180
):

    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("Prompt cannot be empty.")

    url = f"{OLLAMA_BASE_URL}/api/generate"

    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": temperature,
            "num_predict": num_predict
        }
    }

    if system:
        payload["system"] = system

    request_body = json.dumps(payload).encode("utf-8")

    request = Request(
        url,
        data=request_body,
        headers={
            "Content-Type": "application/json"
        },
        method="POST"
    )

    try:

        with urlopen(request, timeout=timeout) as response:

            result = json.loads(
                response.read().decode("utf-8")
            )

        generated_text = result.get("response", "")

        if not generated_text.strip():
            raise RuntimeError(
                "Ollama returned an empty response."
            )

        return {
            "model": result.get("model", model),
            "response": generated_text.strip(),
            "done": result.get("done", False),
            "total_duration": result.get("total_duration"),
            "prompt_eval_count": result.get("prompt_eval_count"),
            "eval_count": result.get("eval_count")
        }

    except HTTPError as error:

        error_body = error.read().decode(
            "utf-8",
            errors="replace"
        )

        raise RuntimeError(
            f"Ollama API error {error.code}: {error_body}"
        ) from error

    except (URLError, TimeoutError) as error:

        raise ConnectionError(
            f"Ollama generation failed: {error}"
        ) from error


# =========================================================
# STANDALONE TEST
# =========================================================

def main():

    print("=" * 70)
    print("STAGE 11 - LOCAL LLM CLIENT TEST")
    print("=" * 70)

    print("\nSTEP 1 - CHECK OLLAMA CONNECTION")

    models = check_ollama_connection()

    model_available = any(
        model.get("name", "").split(":")[0] == "qwen2.5"
        and model.get("name", "").endswith(":3b")
        for model in models
    )

    if not model_available:
        raise RuntimeError(
            "qwen2.5:3b is not available in Ollama."
        )

    print("\nSTEP 2 - GENERATE RESPONSE")

    prompt = """
    Explain Retrieval-Augmented Generation (RAG).

    Requirements:
    1. Give the correct full form of RAG.
    2. Explain it in simple English.
    3. Give one practical example.
    """

    result = generate_with_ollama(
        prompt=prompt,
        temperature=0.2,
        num_predict=300
    )

    print("\nMODEL:", result["model"])

    print("\nGENERATED RESPONSE:")
    print("-" * 70)
    print(result["response"])

    print("\nGENERATION STATISTICS:")
    print("Prompt tokens:", result["prompt_eval_count"])
    print("Generated tokens:", result["eval_count"])
    print("Generation completed:", result["done"])

    assert result["done"] is True

    print("\nLocal LLM client test passed!")


if __name__ == "__main__":
    main()
