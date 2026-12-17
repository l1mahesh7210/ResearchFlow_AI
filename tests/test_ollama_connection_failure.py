
from src.llm_client import generate_with_ollama

print("=" * 65)
print("OLLAMA CONNECTION FAILURE TEST")
print("=" * 65)

# Temporarily simulate an unavailable Ollama server.
import src.llm_client as llm_client

original_url = llm_client.OLLAMA_BASE_URL

try:
    llm_client.OLLAMA_BASE_URL = "http://127.0.0.1:11435"

    try:
        generate_with_ollama(
            prompt="What is generative AI?",
            timeout=5
        )

        print("\nTEST FAILED: Unexpected response received.")

    except ConnectionError as error:
        print("\nTEST PASSED!")
        print("Connection failure handled correctly.")
        print("Error:", error)

finally:
    # Restore the original URL.
    llm_client.OLLAMA_BASE_URL = original_url

print("\nOriginal Ollama URL restored.")
