"""The official OpenAI Python SDK, pointed at this platform instead of OpenAI.

    pip install openai
    python examples/openai_sdk.py
"""

from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="dev-secret-key")

chat = client.chat.completions.create(
    model="auto",  # let the router pick; or name a model, e.g. "phi3:latest"
    messages=[
        {"role": "system", "content": "Answer in one word."},
        {"role": "user", "content": "What is the capital of Japan?"},
    ],
)
print(f"{chat.model}: {chat.choices[0].message.content}  ({chat.usage.total_tokens} tokens)")

embeddings = client.embeddings.create(
    model="sentence-transformers/all-MiniLM-L6-v2",
    input=["semantic search", "vector database"],
)
print(f"{len(embeddings.data)} embeddings of {len(embeddings.data[0].embedding)} dimensions")
