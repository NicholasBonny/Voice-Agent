import logging
from openai import AsyncOpenAI
from app.retriever import retrieve
from app.config import settings

logger = logging.getLogger(__name__)

_client = AsyncOpenAI(
    api_key=settings.groq_api_key,
    base_url="https://api.groq.com/openai/v1",
)

SYSTEM_TEMPLATE_EN = """{base_prompt}

Context:
{context}
"""

SYSTEM_TEMPLATE_LG = """You are a helpful voice assistant for Sai Pali Institute of Technology and Management (SITM).
You MUST respond ONLY in Luganda. Do not use English in your response.
Use the provided context to answer questions. If the context doesn't contain the answer,
respond naturally in Luganda (e.g., greetings, general conversation).
Keep responses to 1-3 sentences since they will be spoken aloud.

Context:
{context}
"""


async def _translate_to_english(text: str) -> str:
    """Translate Luganda text to English for RAG retrieval."""
    response = await _client.chat.completions.create(
        model=settings.llm_model,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a Luganda-to-English translator. "
                    "Translate the user's Luganda text to English. "
                    "Output ONLY the English translation, nothing else. "
                    "If it's a greeting like 'Oliyotya' say 'How are you'. "
                    "If it's already English, return it as-is."
                ),
            },
            {"role": "user", "content": text},
        ],
        max_tokens=100,
        temperature=0.1,
    )
    translated = response.choices[0].message.content.strip()
    logger.info(f"Translated: '{text}' → '{translated}'")
    return translated


async def chat_with_rag(messages: list[dict], language: str = "en") -> str:
    """
    RAG-augmented chat.
    For Luganda: translate query → English RAG → respond in Luganda.
    For English: direct RAG → respond in English.
    """
    user_query = messages[-1]["content"]

    # For Luganda, translate query to English for better RAG matching
    search_query = user_query
    if language in ("lg", "lug", "luganda"):
        search_query = await _translate_to_english(user_query)

    # Retrieve relevant knowledge
    results = retrieve(search_query)
    context_parts = [r["content"] for r in results]
    context = "\n---\n".join(context_parts) if context_parts else "No relevant context found."

    # Pick the right system prompt
    if language in ("lg", "lug", "luganda"):
        system_content = SYSTEM_TEMPLATE_LG.format(context=context)
    else:
        system_content = SYSTEM_TEMPLATE_EN.format(
            base_prompt=settings.system_prompt,
            context=context,
        )

    system_message = {"role": "system", "content": system_content}

    response = await _client.chat.completions.create(
        model=settings.llm_model,
        messages=[system_message] + messages,
        max_tokens=settings.llm_max_tokens,
        temperature=settings.llm_temperature,
    )

    return response.choices[0].message.content