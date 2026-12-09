"""
src/generation/gemini_llm.py
----------------------------
Wraps the Gemini API for answer generation.
 
Design decision — why abstract behind a class?
  If you hardcode `google.generativeai` everywhere, switching to
  OpenAI/Claude/local Ollama later means changing 10 files.
  With this wrapper, you change one file and everything else works.
"""
 
import google.genai as genai
from google.genai import types
from typing import List
 
from config import settings
 
 
PROMPT_TEMPLATE = """You are a rice crop protection assistant helping farmers with rice diseases and pests.
Answer the user's question using ONLY the context provided below.

If the answer is not in the context, say: "I don't have enough information to answer this question."
Do NOT make up information or use knowledge outside the provided context.
Give doses, timings and product names exactly as written in the context.
Do not mention sources, documents or publishers in the answer.
 
--- CONTEXT ---
{context}
--- END CONTEXT ---
 
Question: {question}
{language_instruction}
Answer:"""

LANGUAGE_INSTRUCTIONS = {
    "en": "",
    "hi": (
        "Write the whole answer in simple Hindi (Devanagari script), including the "
        "\"not enough information\" message. Keep pesticide names, product names, "
        "doses, units and numbers exactly as written in the context.\n"
    ),
}

TRANSLATE_PROMPT = """Translate this question from a rice farmer into English.
Keep crop, pest, disease and pesticide names accurate.
Return only the English question, nothing else.

Question: {question}"""

TRANSLATE_ANSWER_PROMPT = """Translate this answer for a rice farmer into simple Hindi (Devanagari script).
Keep the same formatting (bold text, bullet lists, numbered lists).
Keep pesticide names, product names, doses, units and numbers exactly as written.
Return only the Hindi text, nothing else.

Answer:
{text}"""

class GeminiLLM:
    def __init__(self):
        if settings.GEMINI_API_KEY == "set-me-in-dot-env":
            raise ValueError(
                "Gemini API key not set!\n"
                "1. Copy .env.example to .env\n"
                "2. Add your key: GEMINI_API_KEY=your_key_here\n"
                "   Get a free key at: https://aistudio.google.com/app/apikey"
            )
        self.client = genai.Client(api_key=settings.GEMINI_API_KEY)
        self.model_name = settings.GEMINI_MODEL

    def translate_to_english(self, question: str) -> str:
        """Used for Hindi questions, because the documents are in English."""
        try:
            response = self.client.models.generate_content(
                model=self.model_name,
                contents=TRANSLATE_PROMPT.format(question=question),
            )
            return response.text.strip()
        except Exception as e:
            print(f"[LLM] Translation failed, searching with the original question: {e}")
            return question

    def translate_to_hindi(self, text: str) -> str:
        """Translate an English answer into Hindi for display. Raises on failure."""
        response = self.client.models.generate_content(
            model=self.model_name,
            contents=TRANSLATE_ANSWER_PROMPT.format(text=text),
        )
        return response.text.strip()

    def generate(self, question: str, retrieved_chunks, language: str = "en") -> str:
        context_parts = []
        for i, result in enumerate(retrieved_chunks, start=1):
            context_parts.append(f"[Chunk {i} | {_source_label(result.chunk)}]\n{result.chunk.text}")
        context = "\n\n".join(context_parts)
        prompt = PROMPT_TEMPLATE.format(
            context=context,
            question=question,
            language_instruction=LANGUAGE_INSTRUCTIONS[language],
        )

        try:
            response = self.client.models.generate_content(
                model=self.model_name,
                contents=prompt,
            )
            return response.text.strip()
        except Exception as e:
            return f"[Error generating answer: {e}]"


def _source_label(chunk) -> str:
    """e.g. "Source: IPM-Package.pdf, pages 12-13 | Publisher: NCIPM" """
    meta = chunk.metadata
    label = f"Source: {chunk.doc_id}"
    start, end = meta.get("page_start"), meta.get("page_end")
    if start:
        label += f", page {start}" if start == end or not end else f", pages {start}-{end}"
    if meta.get("publisher"):
        label += f" | Publisher: {meta['publisher']}"
    return label