
import time

from src.llm_client import generate_with_ollama


MODEL = "qwen2.5:3b"

TEST_PROMPT = """
Explain what Generative AI is in simple English.

Use only the information in this prompt:
Generative AI is a type of artificial intelligence
that can generate new content such as text, images,
audio, and other forms of media.

Keep the answer clear and concise.
"""


CONFIGURATIONS = [
    {
        "name": "Configuration 1 - Low temperature",
        "temperature": 0.1,
        "num_predict": 150,
    },
    {
        "name": "Configuration 2 - Balanced",
        "temperature": 0.2,
        "num_predict": 250,
    },
    {
        "name": "Configuration 3 - Higher temperature",
        "temperature": 0.5,
        "num_predict": 250,
    },
]


def main():
    print("=" * 70)
    print("STAGE 11 - GENERATION SETTINGS COMPARISON")
    print("=" * 70)

    for config in CONFIGURATIONS:
        print("\n" + "=" * 70)
        print(config["name"])
        print("=" * 70)

        start_time = time.time()

        result = generate_with_ollama(
            prompt=TEST_PROMPT,
            model=MODEL,
            temperature=config["temperature"],
            num_predict=config["num_predict"],
            timeout=300,
        )

        elapsed = time.time() - start_time

        answer = result["response"]

        print("\nANSWER:")
        print(answer)

        print("\nSTATISTICS:")
        print("Temperature:", config["temperature"])
        print("Maximum tokens:", config["num_predict"])
        print("Generated tokens:", result.get("eval_count"))
        print("Prompt tokens:", result.get("prompt_eval_count"))
        print("Generation time:", round(elapsed, 2), "seconds")

    print("\n" + "=" * 70)
    print("GENERATION SETTINGS COMPARISON COMPLETED!")
    print("=" * 70)


if __name__ == "__main__":
    main()
