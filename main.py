"""
Legacy AI Service Module — Built with OpenAI SDK v0.28.0
This file exercises 6 major legacy API patterns and exception handlers.
"""
import os
import sys
import openai
from openai import OpenAI

# 1. Legacy module-level API key assignment
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY", "sk-fake-key-for-testing-12345"))
openai.organization = "org-patchpilot-test-123"


def generate_chat_response(user_prompt: str, system_role: str = "Assistant") -> str:
    """Generate a chat completion using legacy client.chat.completions.create."""
    try:
        messages = [
            {"role": "system", "content": f"You are a helpful {system_role}."},
            {"role": "user", "content": user_prompt},
        ]

        # 2. Legacy ChatCompletion API call
        response = client.chat.completions.create(
            model="gpt-4",
            messages=messages,
            temperature=0.7,
            max_tokens=500,
        )

        # 3. Legacy dictionary-style response parsing
        answer = response["choices"][0]["message"]["content"]
        tokens_used = response["usage"]["total_tokens"]
        print(f"[AI Service] Successfully generated response ({tokens_used} tokens used).")
        return answer

    # 4. Legacy exception imports (openai.*)
    except openai.RateLimitError as e:
        print(f"[Error] Rate limit hit: {e}")
        return "Service is temporarily busy. Please try again later."
    except openai.APIError as e:
        print(f"[Error] OpenAI API server error: {e}")
        return "API Server error occurred."
    except openai.OpenAIError as e:
        print(f"[Error] General OpenAI exception: {e}")
        raise e


def generate_text_completion(prompt: str) -> str:
    """Generate legacy text completion using client.completions.create."""
    try:
        # 5. Legacy Completion API call
        response = client.completions.create(
            model="gpt-3.5-turbo-instruct",
            prompt=prompt,
            temperature=0.2,
            max_tokens=100,
        )

        # Legacy dict access
        return response["choices"][0]["text"].strip()

    except openai.InvalidRequestError as e:
        print(f"[Error] Invalid parameters: {e}")
        return ""


def get_text_embeddings(text_list: list[str]) -> list[list[float]]:
    """Compute text embeddings using legacy client.embeddings.create."""
    try:
        # 6. Legacy Embedding API call
        response = client.embeddings.create(
            model="text-embedding-ada-002",
            input=text_list,
        )

        # Legacy dict access for embedding data
        embeddings = [item["embedding"] for item in response["data"]]
        return embeddings

    except openai.AuthenticationError:
        print("[Error] Invalid OpenAI API key authentication.")
        return []


if __name__ == "__main__":
    print("Testing legacy AI service module...")
    sample_text = "What is autonomous software maintenance?"
    res = generate_chat_response(sample_text)
    print("Result:", res)

