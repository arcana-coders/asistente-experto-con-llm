"""Configuration management for Capalsa RAG system."""

import os
import yaml
from pathlib import Path
from typing import Dict, Any, List
from dotenv import load_dotenv

# Load environment variables
load_dotenv()


class Config:
    """Configuration class for the RAG system."""

    def __init__(self, config_path: str = "config.yaml"):
        """
        Initialize configuration.

        Args:
            config_path: Path to YAML configuration file
        """
        self.config_path = Path(config_path)
        self.config: Dict[str, Any] = self._load_config()

        # Environment variables
        self.gemini_api_key = os.getenv("GEMINI_API_KEY")
        self.ollama_base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
        self.log_level = os.getenv("LOG_LEVEL", "INFO")

    def _load_config(self) -> Dict[str, Any]:
        """Load configuration from YAML file."""
        if not self.config_path.exists():
            raise FileNotFoundError(f"Configuration file not found: {self.config_path}")

        with open(self.config_path, 'r', encoding='utf-8') as f:
            return yaml.safe_load(f)

    @property
    def pdf_source_dir(self) -> Path:
        """Get PDF source directory."""
        return Path(self.config['directories']['pdf_source'])

    @property
    def chromadb_dir(self) -> Path:
        """Get ChromaDB directory."""
        return Path(self.config['directories']['chroma_db'])

    @property
    def embedding_model(self) -> str:
        """Get Ollama embedding model name."""
        return self.config['ollama']['embedding_model']

    @property
    def default_llm(self) -> str:
        """Get default LLM model name."""
        return self.config['ollama'].get('default_llm', 'llama3.1:8b')

    @property
    def llm_models(self) -> List[str]:
        """Get list of available Ollama LLM models."""
        return self.config['ollama']['llm_models']

    @property
    def gemini_model(self) -> str:
        """Get Gemini model name."""
        return self.config['gemini']['model']

    @property
    def gemini_temperature(self) -> float:
        """Get Gemini temperature."""
        return self.config['gemini']['temperature']

    @property
    def collection_name(self) -> str:
        """Get ChromaDB collection name."""
        return self.config['chromadb']['collection_name']

    @property
    def chunk_size(self) -> int:
        """Get chunk size for text splitting."""
        return self.config['pdf_processing']['chunk_size']

    @property
    def chunk_overlap(self) -> int:
        """Get chunk overlap for text splitting."""
        return self.config['pdf_processing']['chunk_overlap']

    @property
    def top_k(self) -> int:
        """Get number of chunks to retrieve."""
        return self.config['query']['top_k']

    @property
    def query_temperature(self) -> float:
        """Get query temperature."""
        return self.config['query']['temperature']

    @property
    def max_tokens(self) -> int:
        """Get max tokens for query response."""
        return self.config['query']['max_tokens']

    def get_all_llm_options(self) -> List[str]:
        """Get all available LLM options including Gemini."""
        llms = self.llm_models.copy()
        if self.gemini_api_key:
            llms.append("gemini")
        return llms


# Global config instance
_config: Config = None


def get_config(config_path: str = "config.yaml") -> Config:
    """
    Get global configuration instance.

    Args:
        config_path: Path to configuration file

    Returns:
        Config instance
    """
    global _config
    if _config is None:
        _config = Config(config_path)
    return _config
