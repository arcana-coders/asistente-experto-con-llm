"""ChromaDB database operations."""

import logging
from pathlib import Path
from typing import List, Optional
import chromadb
from chromadb.config import Settings
from langchain_chroma import Chroma
from langchain_core.documents import Document

from src.config import get_config
from src.embeddings import create_embeddings

logger = logging.getLogger(__name__)


class VectorDatabase:
    """Manage ChromaDB vector database."""

    def __init__(self, persist_directory: Optional[Path] = None):
        """
        Initialize vector database.

        Args:
            persist_directory: Directory to persist ChromaDB data
        """
        self.config = get_config()

        # Set persist directory
        if persist_directory is None:
            persist_directory = self.config.chromadb_dir

        self.persist_directory = Path(persist_directory)
        self.persist_directory.mkdir(parents=True, exist_ok=True)

        # Create embeddings
        self.embeddings = create_embeddings()

        # Initialize ChromaDB client
        self.client = chromadb.PersistentClient(
            path=str(self.persist_directory),
            settings=Settings(
                anonymized_telemetry=False,
                allow_reset=True
            )
        )

        logger.info(f"Initialized ChromaDB at: {self.persist_directory}")

        # Initialize vector store
        self.vectorstore: Optional[Chroma] = None

    def create_collection(self, documents: List[Document], collection_name: Optional[str] = None):
        """
        Create a new collection with documents.

        Args:
            documents: List of documents to add
            collection_name: Name of the collection (default from config)
        """
        if collection_name is None:
            collection_name = self.config.collection_name

        logger.info(f"Creating collection '{collection_name}' with {len(documents)} documents")

        # Create Chroma vector store
        self.vectorstore = Chroma.from_documents(
            documents=documents,
            embedding=self.embeddings,
            collection_name=collection_name,
            persist_directory=str(self.persist_directory),
            client=self.client
        )

        logger.info(f"Collection '{collection_name}' created successfully")

    def load_collection(self, collection_name: Optional[str] = None) -> Chroma:
        """
        Load an existing collection.

        Args:
            collection_name: Name of the collection to load

        Returns:
            Chroma vectorstore instance
        """
        if collection_name is None:
            collection_name = self.config.collection_name

        logger.info(f"Loading collection '{collection_name}'")

        self.vectorstore = Chroma(
            collection_name=collection_name,
            embedding_function=self.embeddings,
            persist_directory=str(self.persist_directory),
            client=self.client
        )

        # Get collection stats
        collection = self.client.get_collection(collection_name)
        count = collection.count()
        logger.info(f"Loaded collection '{collection_name}' with {count} documents")

        return self.vectorstore

    def add_documents(self, documents: List[Document]):
        """
        Add documents to existing collection.

        Args:
            documents: List of documents to add
        """
        if self.vectorstore is None:
            raise ValueError("Vector store not initialized. Call create_collection or load_collection first.")

        logger.info(f"Adding {len(documents)} documents to collection")
        self.vectorstore.add_documents(documents)
        logger.info("Documents added successfully")

    def search(self, query: str, k: Optional[int] = None) -> List[Document]:
        """
        Search for similar documents.

        Args:
            query: Search query
            k: Number of results to return (default from config)

        Returns:
            List of relevant documents
        """
        if self.vectorstore is None:
            raise ValueError("Vector store not initialized. Call load_collection first.")

        if k is None:
            k = self.config.top_k

        logger.info(f"Searching for: '{query}' (top {k} results)")

        results = self.vectorstore.similarity_search(query, k=k)

        logger.info(f"Found {len(results)} results")
        return results

    def search_with_scores(self, query: str, k: Optional[int] = None) -> List[tuple]:
        """
        Search for similar documents with relevance scores.

        Args:
            query: Search query
            k: Number of results to return (default from config)

        Returns:
            List of tuples (document, score)
        """
        if self.vectorstore is None:
            raise ValueError("Vector store not initialized. Call load_collection first.")

        if k is None:
            k = self.config.top_k

        logger.info(f"Searching with scores for: '{query}' (top {k} results)")

        results = self.vectorstore.similarity_search_with_score(query, k=k)

        logger.info(f"Found {len(results)} results")
        return results

    def search_by_tracking_number(self, tracking_number: str) -> List[Document]:
        """
        Fetch documents by exact tracking number using Chroma metadata filter.

        Args:
            tracking_number: DHL AWB/guía number

        Returns:
            List of matching Document objects
        """
        if self.vectorstore is None:
            raise ValueError("Vector store not initialized. Call load_collection first.")

        collection_name = self.config.collection_name
        collection = self.client.get_collection(collection_name)

        try:
            res = collection.get(where={"tracking_number": tracking_number}, include=["documents", "metadatas"])
        except TypeError:
            # Older chroma may use 'where_document' naming; rethrow if unsupported
            res = collection.get(where={"tracking_number": tracking_number}, include=["documents", "metadatas"])

        docs: List[Document] = []
        for doc_text, meta in zip(res.get("documents", []) or [], res.get("metadatas", []) or []):
            docs.append(Document(page_content=doc_text or "", metadata=meta or {}))

        return docs

    def search_by_recipient(self, recipient_query: str) -> List[Document]:
        """
        Search documents by recipient name (partial match via collection scan).

        Args:
            recipient_query: Recipient name or partial name

        Returns:
            List of matching Document objects
        """
        if self.vectorstore is None:
            raise ValueError("Vector store not initialized. Call load_collection first.")

        collection_name = self.config.collection_name
        collection = self.client.get_collection(collection_name)

        # Get all documents and filter by recipient (Chroma doesn't support LIKE or $contains)
        res = collection.get(include=["documents", "metadatas"])
        
        recipient_lower = recipient_query.lower()
        matching_docs: List[Document] = []
        
        for doc_text, meta in zip(res.get("documents", []) or [], res.get("metadatas", []) or []):
            recipient_meta = (meta or {}).get("recipient", "").lower()
            if recipient_meta and recipient_lower in recipient_meta:
                matching_docs.append(Document(page_content=doc_text or "", metadata=meta or {}))
        
        return matching_docs

    def search_by_asin(self, asin: str) -> List[Document]:
        """
        Fetch documents by exact ASIN using Chroma metadata filter.

        Args:
            asin: Amazon Standard Identification Number (e.g., B0DF4YTB5J)

        Returns:
            List of matching Document objects
        """
        if self.vectorstore is None:
            raise ValueError("Vector store not initialized. Call load_collection first.")

        collection_name = self.config.collection_name
        collection = self.client.get_collection(collection_name)

        try:
            res = collection.get(where={"asin": asin}, include=["documents", "metadatas"])
        except TypeError:
            # Fallback for older chroma versions
            res = collection.get(where={"asin": asin}, include=["documents", "metadatas"])

        docs: List[Document] = []
        for doc_text, meta in zip(res.get("documents", []) or [], res.get("metadatas", []) or []):
            docs.append(Document(page_content=doc_text or "", metadata=meta or {}))

        return docs

    def delete_collection(self, collection_name: Optional[str] = None):
        """
        Delete a collection.

        Args:
            collection_name: Name of collection to delete
        """
        if collection_name is None:
            collection_name = self.config.collection_name

        logger.warning(f"Deleting collection '{collection_name}'")

        try:
            self.client.delete_collection(collection_name)
            logger.info(f"Collection '{collection_name}' deleted successfully")
        except Exception as e:
            logger.error(f"Error deleting collection: {e}")

        self.vectorstore = None

    def collection_exists(self, collection_name: Optional[str] = None) -> bool:
        """
        Check if a collection exists.

        Args:
            collection_name: Name of collection to check

        Returns:
            True if collection exists
        """
        if collection_name is None:
            collection_name = self.config.collection_name

        try:
            collections = self.client.list_collections()
            return any(c.name == collection_name for c in collections)
        except Exception as e:
            logger.error(f"Error checking collection existence: {e}")
            return False

    def get_collection_count(self, collection_name: Optional[str] = None) -> int:
        """
        Get number of documents in collection.

        Args:
            collection_name: Name of collection

        Returns:
            Number of documents
        """
        if collection_name is None:
            collection_name = self.config.collection_name

        try:
            collection = self.client.get_collection(collection_name)
            return collection.count()
        except Exception as e:
            logger.error(f"Error getting collection count: {e}")
            return 0

    def get_vectorstore(self) -> Chroma:
        """
        Get the Chroma vectorstore instance.

        Returns:
            Chroma vectorstore
        """
        if self.vectorstore is None:
            raise ValueError("Vector store not initialized. Call load_collection first.")

        return self.vectorstore
