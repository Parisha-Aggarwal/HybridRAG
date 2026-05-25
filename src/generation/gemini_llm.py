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
 
 
PROMPT_TEMPLATE = """You are a helpful assistant. Answer the user's question using ONLY the context provided below.
 
If the answer is not in the context, say: "I don't have enough information to answer this question."
Do NOT make up information or use knowledge outside the provided context.
 
--- CONTEXT ---
{context}
--- END CONTEXT ---
 
Question: {question}
 
Answer:"""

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

    def generate(self, question: str, retrieved_chunks) -> str:
        context_parts = []
        for i, result in enumerate(retrieved_chunks, start=1):
            context_parts.append(
                f"[Chunk {i} | Source: {result.chunk.doc_id}]\n{result.chunk.text}")
        context = "\n\n".join(context_parts)
        prompt = PROMPT_TEMPLATE.format(context=context, question=question)

        try:
            response = self.client.models.generate_content(
                model=self.model_name,
                contents=prompt,
            )
            return response.text.strip()
        except Exception as e:
            return f"[Error generating answer: {e}]"