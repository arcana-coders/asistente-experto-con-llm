"""Process PDF files and extract text content."""

import logging
from pathlib import Path
from typing import List, Dict, Tuple
from pypdf import PdfReader
from pdf2image import convert_from_path
import pytesseract
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

from src.config import get_config
from src.metadata_extractor import MetadataExtractor

logger = logging.getLogger(__name__)

# Set Tesseract path for Windows (default installation location)
pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'


class PDFProcessor:
    """Process PDF files and extract structured content."""

    def __init__(self):
        """Initialize PDF processor."""
        self.config = get_config()
        self.metadata_extractor = MetadataExtractor()

        # Initialize text splitter
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.config.chunk_size,
            chunk_overlap=self.config.chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", " ", ""]
        )

    def process_pdf(self, pdf_path: Path) -> Tuple[str, Dict[str, str]]:
        """
        Process a single PDF file using OCR.

        Args:
            pdf_path: Path to PDF file

        Returns:
            Tuple of (extracted_text, metadata)
        """
        try:
            logger.info(f"Processing PDF with OCR: {pdf_path}")

            # First, try to extract text directly with pypdf (faster if text is selectable)
            reader = PdfReader(str(pdf_path))
            text_parts = []

            for page in reader.pages:
                page_text = page.extract_text()
                if page_text:
                    text_parts.append(page_text)

            direct_text = "\n".join(text_parts)

            # If no text extracted or very little text, use OCR
            if len(direct_text.strip()) < 50:
                logger.info(f"Text extraction yielded little content ({len(direct_text)} chars), using OCR...")

                # Convert PDF to images
                images = convert_from_path(
                    str(pdf_path),
                    dpi=300,  # Higher DPI for better OCR accuracy
                    poppler_path=None  # Will use system poppler if available
                )

                # Perform OCR on each page
                ocr_texts = []
                for i, image in enumerate(images):
                    logger.debug(f"Performing OCR on page {i+1}/{len(images)}")
                    # Use Spanish + English for better accuracy
                    page_text = pytesseract.image_to_string(image, lang='spa+eng')
                    ocr_texts.append(page_text)

                text = "\n".join(ocr_texts)
                logger.info(f"OCR extracted {len(text)} characters from {len(images)} pages")
            else:
                text = direct_text
                logger.info(f"Directly extracted {len(text)} characters")

            # Extract metadata from filename
            filename_metadata = self.metadata_extractor.extract_from_filename(
                pdf_path.name,
                pdf_path
            )

            # Extract metadata from content
            content_metadata = self.metadata_extractor.extract_from_content(text)

            # Combine metadata
            metadata = self.metadata_extractor.combine_metadata(
                filename_metadata,
                content_metadata
            )

            logger.debug(f"Total extracted {len(text)} characters from {pdf_path.name}")
            logger.debug(f"Metadata: {metadata}")

            return text, metadata

        except Exception as e:
            logger.error(f"Error processing PDF {pdf_path}: {e}")
            raise

    def create_documents(self, pdf_path: Path) -> List[Document]:
        """
        Create LangChain documents from a PDF file.

        Args:
            pdf_path: Path to PDF file

        Returns:
            List of Document objects with metadata
        """
        # Process PDF
        text, metadata = self.process_pdf(pdf_path)

        # Prepend a compact header with key metadata so embeddings capture IDs
        header_parts = []
        if metadata.get("product_name"):
            header_parts.append(f"PRODUCTO: {metadata['product_name']}")
        if metadata.get("asin"):
            header_parts.append(f"ASIN: {metadata['asin']}")
        if metadata.get("tracking_number"):
            header_parts.append(f"TRACKING: {metadata['tracking_number']}")
        if metadata.get("date"):
            header_parts.append(f"FECHA: {metadata['date']}")

        header_text = " | ".join(header_parts)
        combined_text = (header_text + "\n\n" + text) if header_text else text

        # Create a single document with full text
        full_doc = Document(
            page_content=combined_text,
            metadata=metadata
        )

        # Split into chunks
        documents = self.text_splitter.split_documents([full_doc])

        # Ensure all chunks have the same metadata
        for doc in documents:
            doc.metadata.update(metadata)

        logger.info(f"Created {len(documents)} document chunks from {pdf_path.name}")

        return documents

    def process_directory(self, directory: Path) -> List[Document]:
        """
        Process all PDF files in a directory recursively.

        Args:
            directory: Directory containing PDF files

        Returns:
            List of all documents from all PDFs
        """
        all_documents = []
        pdf_files = list(directory.rglob("*.pdf"))

        logger.info(f"Found {len(pdf_files)} PDF files in {directory}")

        for pdf_file in pdf_files:
            try:
                documents = self.create_documents(pdf_file)
                all_documents.extend(documents)
            except Exception as e:
                logger.error(f"Failed to process {pdf_file}: {e}")
                continue

        logger.info(f"Processed {len(pdf_files)} PDFs into {len(all_documents)} document chunks")

        return all_documents


def find_all_pdfs(root_dir: Path) -> List[Path]:
    """
    Find all PDF files in directory and subdirectories.

    Args:
        root_dir: Root directory to search

    Returns:
        List of PDF file paths
    """
    pdf_files = list(root_dir.rglob("*.pdf"))
    logger.info(f"Found {len(pdf_files)} PDF files in {root_dir}")
    return pdf_files
