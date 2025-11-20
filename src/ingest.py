"""Ingest PDF files into ChromaDB vector database."""

import logging
import argparse
from pathlib import Path
from tqdm import tqdm
from colorama import Fore, Style, init as colorama_init

from src.config import get_config
from src.pdf_processor import PDFProcessor
from src.database import VectorDatabase

# Initialize colorama for colored terminal output
colorama_init(autoreset=True)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def setup_logging(log_level: str = "INFO"):
    """
    Set up logging configuration.

    Args:
        log_level: Logging level (DEBUG, INFO, WARNING, ERROR)
    """
    numeric_level = getattr(logging, log_level.upper(), None)
    if not isinstance(numeric_level, int):
        raise ValueError(f'Invalid log level: {log_level}')

    logging.basicConfig(
        level=numeric_level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        force=True
    )


def ingest_pdfs(
    source_dir: Path,
    recreate: bool = False,
    batch_size: int = 10
):
    """
    Ingest PDF files into ChromaDB.

    Args:
        source_dir: Directory containing PDF files
        recreate: Whether to recreate the collection
        batch_size: Number of PDFs to process in each batch
    """
    print(f"\n{Fore.CYAN}{'='*60}")
    print(f"{Fore.CYAN}Capalsa RAG - PDF Ingestion Pipeline")
    print(f"{Fore.CYAN}{'='*60}\n")

    # Initialize components
    config = get_config()
    processor = PDFProcessor()
    db = VectorDatabase()

    # Check if collection exists
    collection_exists = db.collection_exists()

    if collection_exists and recreate:
        print(f"{Fore.YELLOW}[!] Deleting existing collection...")
        db.delete_collection()
        collection_exists = False

    # Find all PDF files
    print(f"{Fore.CYAN}[*] Scanning for PDF files in: {source_dir}")
    pdf_files = list(source_dir.rglob("*.pdf"))
    print(f"{Fore.GREEN}[OK] Found {len(pdf_files)} PDF files\n")

    if len(pdf_files) == 0:
        print(f"{Fore.RED}[ERROR] No PDF files found in {source_dir}")
        return

    # Process PDFs in batches
    all_documents = []
    failed_files = []

    print(f"{Fore.CYAN}[*] Processing PDF files...")
    print(f"{Fore.WHITE}    Cada archivo se procesara con OCR, esto puede tomar tiempo...\n")

    with tqdm(total=len(pdf_files), desc="Processing PDFs", unit="file") as pbar:
        for i, pdf_file in enumerate(pdf_files, 1):
            try:
                # Print periodic status updates
                if i % 10 == 0:
                    print(f"\n{Fore.CYAN}[TRABAJANDO] Procesando archivo {i}/{len(pdf_files)}... Sistema trabajando correctamente")
                    print(f"{Fore.WHITE}   Ultimo archivo: {pdf_file.name}")
                    print(f"{Fore.WHITE}   Total chunks creados hasta ahora: {len(all_documents)}\n")

                # Process PDF
                documents = processor.create_documents(pdf_file)
                all_documents.extend(documents)

                pbar.set_postfix_str(f"Chunks: {len(all_documents)}")

            except Exception as e:
                print(f"\n{Fore.RED}[ERROR] Error en {pdf_file.name}: {e}")
                logger.error(f"Failed to process {pdf_file}: {e}")
                failed_files.append(pdf_file)

            pbar.update(1)

    print(f"\n{Fore.GREEN}[OK] Processed {len(pdf_files) - len(failed_files)} PDFs successfully")
    print(f"{Fore.GREEN}[OK] Created {len(all_documents)} document chunks")

    if failed_files:
        print(f"{Fore.YELLOW}[!] Failed to process {len(failed_files)} files:")
        for failed_file in failed_files[:5]:  # Show first 5
            print(f"  - {failed_file}")
        if len(failed_files) > 5:
            print(f"  ... and {len(failed_files) - 5} more")

    # Create or update vector database
    print(f"\n{Fore.CYAN}[*] Creating vector database...")
    print(f"{Fore.WHITE}   Esto generara embeddings con Ollama (nomic-embed-text)")
    print(f"{Fore.WHITE}   Total de chunks a procesar: {len(all_documents)}")
    print(f"{Fore.CYAN}[TRABAJANDO] Procesando... (esto puede tomar varios minutos)\n")

    if collection_exists and not recreate:
        print(f"{Fore.YELLOW}[!] Collection already exists. Adding new documents...")
        db.load_collection()
        db.add_documents(all_documents)
    else:
        print(f"{Fore.CYAN}[*] Creating new collection...")
        db.create_collection(all_documents)

    print(f"{Fore.GREEN}[OK] Embeddings creados y documentos almacenados en ChromaDB")

    # Get final stats
    doc_count = db.get_collection_count()

    print(f"\n{Fore.GREEN}{'='*60}")
    print(f"{Fore.GREEN}[COMPLETADO] Ingestion Complete!")
    print(f"{Fore.GREEN}{'='*60}")
    print(f"{Fore.WHITE}  Collection: {Fore.CYAN}{config.collection_name}")
    print(f"{Fore.WHITE}  Total documents: {Fore.CYAN}{doc_count}")
    print(f"{Fore.WHITE}  Database location: {Fore.CYAN}{config.chromadb_dir}")
    print(f"{Fore.GREEN}{'='*60}\n")


def main():
    """Main entry point for ingestion script."""
    parser = argparse.ArgumentParser(
        description="Ingest DHL PDF shipping labels into ChromaDB"
    )

    parser.add_argument(
        "--source",
        type=str,
        default="retrasados",
        help="Source directory containing PDFs (default: retrasados)"
    )

    parser.add_argument(
        "--recreate",
        action="store_true",
        help="Recreate collection (delete existing data)"
    )

    parser.add_argument(
        "--config",
        type=str,
        default="config.yaml",
        help="Path to configuration file (default: config.yaml)"
    )

    parser.add_argument(
        "--log-level",
        type=str,
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging level (default: INFO)"
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=10,
        help="Batch size for processing (default: 10)"
    )

    args = parser.parse_args()

    # Set up logging
    setup_logging(args.log_level)

    # Get configuration
    config = get_config(args.config)

    # Determine source directory
    source_dir = Path(args.source)
    if not source_dir.exists():
        print(f"{Fore.RED}[ERROR] Source directory does not exist: {source_dir}")
        return

    # Run ingestion
    try:
        ingest_pdfs(
            source_dir=source_dir,
            recreate=args.recreate,
            batch_size=args.batch_size
        )
    except Exception as e:
        print(f"\n{Fore.RED}[ERROR] Error during ingestion: {e}")
        logger.exception("Ingestion failed")
        raise


if __name__ == "__main__":
    main()
