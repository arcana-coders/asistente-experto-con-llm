"""Custom Gemini wrapper compatible with LangChain interface."""

from typing import Any, List, Optional
import google.generativeai as genai
from langchain_core.messages import BaseMessage, AIMessage
from langchain_core.prompts import ChatPromptTemplate


class GeminiWrapper:
    """
    Custom Gemini wrapper that's compatible with LangChain interface.

    This wrapper avoids dependency conflicts between langchain-google-genai
    and google-generativeai by using the Google AI SDK directly.
    """

    def __init__(self, model: str, api_key: str, temperature: float = 0.7):
        """
        Initialize Gemini wrapper.

        Args:
            model: Gemini model name (e.g., "gemini-1.5-flash", "gemini-2.5-flash")
            api_key: Google API key
            temperature: Temperature for generation (0.0 to 1.0)
        """
        self.model_name = model
        self.temperature = temperature

        # Configure Google AI SDK
        genai.configure(api_key=api_key)

        # Create model instance
        self.model = genai.GenerativeModel(model_name=model)

    def invoke(self, prompt: Any) -> AIMessage:
        """
        Invoke the model with a prompt (LangChain-compatible interface).

        Args:
            prompt: ChatPromptTemplate or similar prompt object

        Returns:
            AIMessage with the response content
        """
        # Extract text from prompt
        if isinstance(prompt, ChatPromptTemplate):
            # If it's a ChatPromptTemplate, format it
            text = str(prompt)
        elif hasattr(prompt, 'messages'):
            # If it has messages attribute, extract content
            text = self._extract_text_from_messages(prompt.messages)
        else:
            # Otherwise convert to string
            text = str(prompt)

        # Generate response using Gemini
        response = self.model.generate_content(
            text,
            generation_config=genai.GenerationConfig(
                temperature=self.temperature,
            )
        )

        # Return as AIMessage (LangChain format)
        return AIMessage(content=response.text)

    def _extract_text_from_messages(self, messages: List[Any]) -> str:
        """
        Extract text content from list of messages.

        Args:
            messages: List of message objects

        Returns:
            Combined text content
        """
        texts = []
        for msg in messages:
            if isinstance(msg, BaseMessage):
                texts.append(msg.content)
            elif isinstance(msg, dict) and 'content' in msg:
                texts.append(msg['content'])
            elif isinstance(msg, str):
                texts.append(msg)
            else:
                texts.append(str(msg))

        return "\n\n".join(texts)
