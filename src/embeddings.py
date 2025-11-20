"""Embedding generation using Ollama."""

import logging
from typing import List
from langchain_ollama import OllamaEmbeddings

from src.config import get_config

logger = logging.getLogger(__name__)


class EmbeddingGenerator:
    """Generate embeddings using Ollama."""

    def __init__(self):
        """Initialize embedding generator."""
        self.config = get_config()

        # Initialize Ollama embeddings
        self.embeddings = OllamaEmbeddings(
            model=self.config.embedding_model,
            base_url=self.config.ollama_base_url
        )

        logger.info(f"Initialized Ollama embeddings with model: {self.config.embedding_model}")

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """
        Generate embeddings for a list of documents.

        Args:
            texts: List of text documents

        Returns:
            List of embedding vectors
        """
        try:
            embeddings = self.embeddings.embed_documents(texts)
            logger.debug(f"Generated {len(embeddings)} embeddings")
            return embeddings
        except Exception as e:
            logger.error(f"Error generating embeddings: {e}")
            raise

    def embed_query(self, text: str) -> List[float]:
        """
        Generate embedding for a single query.

        Args:
            text: Query text

        Returns:
            Embedding vector
        """
        try:
            embedding = self.embeddings.embed_query(text)
            logger.debug(f"Generated query embedding with dimension {len(embedding)}")
            return embedding
        except Exception as e:
            logger.error(f"Error generating query embedding: {e}")
            raise

    def get_langchain_embeddings(self) -> OllamaEmbeddings:
        """
        Get the LangChain embeddings object.

        Returns:
            OllamaEmbeddings instance
        """
        return self.embeddings


def create_embeddings() -> OllamaEmbeddings:
    """
    Create and return Ollama embeddings instance.

    Returns:
        OllamaEmbeddings instance
    """
    config = get_config()
    embeddings = OllamaEmbeddings(
        model=config.embedding_model,
        base_url=config.ollama_base_url
    )
    logger.info(f"Created Ollama embeddings with model: {config.embedding_model}")
    return embeddings
