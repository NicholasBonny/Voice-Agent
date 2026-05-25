from openai import AsyncOpenAI
from app.retriever import retrieve
from app.config import settings

_client = AsyncOpenAI(
    api_key=settings.groq_api_key,
    base_url="https://api.groq.com/openai/v1",
)

SYSTEM_TEMPLATE = """{base_prompt}

Context:
{context}
"""


async def chat_with_rag(messages: list[dict]) -> str:
    """
    1. Take the latest user message as a retrieval query
    2. Fetch relevant chunks from Pinecone
    3. Inject them as context into the system prompt
    4. Generate a concise, voice-friendly response
    """
    user_query = messages[-1]["content"]

    # Retrieve relevant knowledge
    results = retrieve(user_query)
    context_parts = [r["content"] for r in results]
    context = "\n---\n".join(context_parts) if context_parts else "No relevant context found."

    system_message = {
        "role": "system",
        "content": SYSTEM_TEMPLATE.format(
            base_prompt=settings.system_prompt,
            context=context,
        ),
    }

    response = await _client.chat.completions.create(
        model=settings.llm_model,
        messages=[system_message] + messages,
        max_tokens=settings.llm_max_tokens,
        temperature=settings.llm_temperature,
    )

    return response.choices[0].message.content


async def chat_without_rag(messages: list[dict]) -> str:
    """Fallback: plain LLM call without retrieval (for general conversation)."""
    system_message = {"role": "system", "content": settings.system_prompt}

    response = await _client.chat.completions.create(
        model=settings.llm_model,
        messages=[system_message] + messages,
        max_tokens=settings.llm_max_tokens,
        temperature=settings.llm_temperature,
    )

    return response.choices[0].message.content
