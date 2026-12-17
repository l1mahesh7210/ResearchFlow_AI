
import json
import pytest
from unittest.mock import patch, MagicMock
from urllib.error import URLError, HTTPError

import src.llm_client as llm


# =========================================================
# MOCK RESPONSE
# =========================================================

def mock_response(data):
    response = MagicMock()
    response.read.return_value = json.dumps(data).encode("utf-8")
    response.__enter__.return_value = response
    response.__exit__.return_value = False
    return response


# =========================================================
# TEST 1 - OLLAMA CONNECTION
# =========================================================

def test_check_ollama_connection():
    models = [
        {"name": "qwen2.5:3b"},
        {"name": "llama3:8b"}
    ]

    with patch(
        "src.llm_client.urlopen",
        return_value=mock_response({"models": models})
    ):
        result = llm.check_ollama_connection()

    assert result == models
    assert len(result) == 2


def test_check_ollama_connection_empty_models():
    with patch(
        "src.llm_client.urlopen",
        return_value=mock_response({"models": []})
    ):
        result = llm.check_ollama_connection()

    assert result == []


def test_check_ollama_connection_missing_models():
    with patch(
        "src.llm_client.urlopen",
        return_value=mock_response({})
    ):
        result = llm.check_ollama_connection()

    assert result == []


def test_check_ollama_connection_failure():
    with patch(
        "src.llm_client.urlopen",
        side_effect=URLError("Connection refused")
    ):
        with pytest.raises(ConnectionError):
            llm.check_ollama_connection()


def test_check_ollama_connection_timeout():
    with patch(
        "src.llm_client.urlopen",
        side_effect=TimeoutError("Request timed out")
    ):
        with pytest.raises(ConnectionError):
            llm.check_ollama_connection()


# =========================================================
# TEST 2 - REQUEST VALIDATION
# =========================================================

@pytest.mark.parametrize(
    "prompt",
    ["", "   ", None, 123]
)
def test_generate_rejects_invalid_prompt(prompt):
    with pytest.raises(ValueError):
        llm.generate_with_ollama(prompt=prompt)


# =========================================================
# TEST 3 - SUCCESSFUL GENERATION
# =========================================================

def test_generate_with_ollama_success():
    response_data = {
        "model": "qwen2.5:3b",
        "response": "RAG stands for Retrieval-Augmented Generation.",
        "done": True,
        "total_duration": 1000000,
        "prompt_eval_count": 50,
        "eval_count": 20
    }

    with patch(
        "src.llm_client.urlopen",
        return_value=mock_response(response_data)
    ) as mocked_urlopen:

        result = llm.generate_with_ollama(
            prompt="Explain RAG."
        )

    assert result["model"] == "qwen2.5:3b"
    assert "Retrieval-Augmented Generation" in result["response"]
    assert result["done"] is True
    assert result["prompt_eval_count"] == 50
    assert result["eval_count"] == 20

    request = mocked_urlopen.call_args.args[0]
    payload = json.loads(request.data.decode("utf-8"))

    assert payload["model"] == "qwen2.5:3b"
    assert payload["prompt"] == "Explain RAG."
    assert payload["stream"] is False


def test_generate_strips_response_whitespace():
    response_data = {
        "response": "  RAG is useful.  ",
        "done": True
    }

    with patch(
        "src.llm_client.urlopen",
        return_value=mock_response(response_data)
    ):
        result = llm.generate_with_ollama("Explain RAG.")

    assert result["response"] == "RAG is useful."


def test_generate_uses_custom_model():
    response_data = {
        "model": "custom-model",
        "response": "Test response",
        "done": True
    }

    with patch(
        "src.llm_client.urlopen",
        return_value=mock_response(response_data)
    ) as mocked_urlopen:

        result = llm.generate_with_ollama(
            prompt="Test",
            model="custom-model"
        )

    payload = json.loads(
        mocked_urlopen.call_args.args[0].data.decode("utf-8")
    )

    assert payload["model"] == "custom-model"
    assert result["model"] == "custom-model"


def test_generate_includes_system_instruction():
    response_data = {
        "response": "Grounded response",
        "done": True
    }

    with patch(
        "src.llm_client.urlopen",
        return_value=mock_response(response_data)
    ) as mocked_urlopen:

        llm.generate_with_ollama(
            prompt="Explain RAG.",
            system="Use only supplied evidence."
        )

    payload = json.loads(
        mocked_urlopen.call_args.args[0].data.decode("utf-8")
    )

    assert payload["system"] == "Use only supplied evidence."


def test_generate_without_system_instruction():
    response_data = {
        "response": "Test response",
        "done": True
    }

    with patch(
        "src.llm_client.urlopen",
        return_value=mock_response(response_data)
    ) as mocked_urlopen:

        llm.generate_with_ollama(prompt="Test")

    payload = json.loads(
        mocked_urlopen.call_args.args[0].data.decode("utf-8")
    )

    assert "system" not in payload


def test_generate_passes_custom_options():
    response_data = {
        "response": "Test response",
        "done": True
    }

    with patch(
        "src.llm_client.urlopen",
        return_value=mock_response(response_data)
    ) as mocked_urlopen:

        llm.generate_with_ollama(
            prompt="Test",
            temperature=0.5,
            num_predict=200,
            timeout=60
        )

    payload = json.loads(
        mocked_urlopen.call_args.args[0].data.decode("utf-8")
    )

    assert payload["options"]["temperature"] == 0.5
    assert payload["options"]["num_predict"] == 200
    assert mocked_urlopen.call_args.kwargs["timeout"] == 60


# =========================================================
# TEST 4 - EMPTY RESPONSE
# =========================================================

def test_generate_rejects_empty_response():
    response_data = {
        "response": "",
        "done": True
    }

    with patch(
        "src.llm_client.urlopen",
        return_value=mock_response(response_data)
    ):
        with pytest.raises(RuntimeError, match="empty response"):
            llm.generate_with_ollama("Explain RAG.")


def test_generate_rejects_whitespace_response():
    response_data = {
        "response": "   ",
        "done": True
    }

    with patch(
        "src.llm_client.urlopen",
        return_value=mock_response(response_data)
    ):
        with pytest.raises(RuntimeError, match="empty response"):
            llm.generate_with_ollama("Explain RAG.")


# =========================================================
# TEST 5 - HTTP ERROR HANDLING
# =========================================================

def test_generate_handles_http_error():
    error = HTTPError(
        url="http://localhost:11434/api/generate",
        code=404,
        msg="Not Found",
        hdrs=None,
        fp=None
    )

    with patch(
        "src.llm_client.urlopen",
        side_effect=error
    ):
        with pytest.raises(RuntimeError, match="404"):
            llm.generate_with_ollama("Explain RAG.")


def test_generate_handles_connection_error():
    with patch(
        "src.llm_client.urlopen",
        side_effect=URLError("Connection refused")
    ):
        with pytest.raises(ConnectionError):
            llm.generate_with_ollama("Explain RAG.")


def test_generate_handles_timeout():
    with patch(
        "src.llm_client.urlopen",
        side_effect=TimeoutError("Request timed out")
    ):
        with pytest.raises(ConnectionError):
            llm.generate_with_ollama("Explain RAG.")


# =========================================================
# TEST 6 - RESPONSE DEFAULT VALUES
# =========================================================

def test_generate_handles_missing_optional_fields():
    response_data = {
        "response": "RAG response"
    }

    with patch(
        "src.llm_client.urlopen",
        return_value=mock_response(response_data)
    ):
        result = llm.generate_with_ollama("Explain RAG.")

    assert result["response"] == "RAG response"
    assert result["done"] is False
    assert result["total_duration"] is None
    assert result["prompt_eval_count"] is None
    assert result["eval_count"] is None
