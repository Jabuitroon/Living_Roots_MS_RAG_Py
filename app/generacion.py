"""
generacion.py — arma el prompt aumentado a partir del top-k de retrieval.

Importante (decisión de la spec, sección 1): este módulo NO llama a
ningún LLM. Solo prepara el texto (system + user) que NestJS va a mandar
a Groq con el Vercel AI SDK, tal como ya lo tiene implementado. Mantener
esta separación es lo que permite testear el armado del prompt sin gastar
cuota de generación, y sin acoplar el microservicio Python a un proveedor
de LLM específico.
"""

from __future__ import annotations

from typing import Any, TypedDict

SYSTEM_PROMPT = """
Eres el asistente de Living Root, un proyecto que documenta el conocimiento
tradicional de plantas medicinales de la comunidad de Morales, Cauca.

Reglas:
- Responde ÚNICAMENTE con base en el CONTEXTO proporcionado a continuación.
- Si el contexto no contiene información suficiente para responder, dilo
  explícitamente en vez de inventar o completar con conocimiento general.
- Cuando menciones una planta o tratamiento, usa el nombre tal como aparece
  en el contexto.
- Responde siempre en español; no generes palabras ni frases en Nasa Yuwe.
- Sé conciso. No repitas el contexto completo en la respuesta.
""".strip()


class AugmentedPrompt(TypedDict):
    system: str
    user: str


def format_context(chunks: list[dict[str, Any]]) -> str:
    """
    Bloque de contexto numerado, con la fuente (herb_id/source_id) de cada
    chunk. El número entre corchetes le da a generacion.py (y a quien audite
    después, ver cp5_produccion.py) una forma de rastrear de dónde salió
    cada afirmación de la respuesta.
    """
    if not chunks:
        return "(sin resultados relevantes en la base de conocimiento)"

    lines = []
    for i, chunk in enumerate(chunks, start=1):
        lines.append(
            f"[{i}] (herb_id={chunk['herb_id']}, fuente={chunk['source_type']}/{chunk['source_id']})\n"
            f"{chunk['content']}"
        )
    return "\n\n".join(lines)


def build_user_message(question: str, chunks: list[dict[str, Any]]) -> str:
    context = format_context(chunks)
    return f"CONTEXTO:\n{context}\n\nPREGUNTA DEL USUARIO:\n{question}"


def build_augmented_prompt(question: str, chunks: list[dict[str, Any]]) -> AugmentedPrompt:
    """
    Punto de entrada. NestJS toma 'system' y 'user' tal cual y los manda
    a Groq como los dos primeros mensajes de la conversación.
    """
    return {
        "system": SYSTEM_PROMPT,
        "user": build_user_message(question, chunks),
    }
