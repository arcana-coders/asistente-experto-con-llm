"""Process product images and extract information."""

import logging
from pathlib import Path
from typing import List, Dict, Tuple
from PIL import Image
import pytesseract
import re
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

from src.config import get_config

logger = logging.getLogger(__name__)

# Set Tesseract path for Windows
pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'


class ImageProcessor:
    """Process product images and extract structured content."""

    def __init__(self):
        """Initialize image processor."""
        self.config = get_config()

        # Initialize text splitter
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.config.chunk_size,
            chunk_overlap=self.config.chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", " ", ""]
        )

    def extract_metadata_from_filename(self, filename: str) -> Dict[str, str]:
        """
        Extract metadata from image filename.
        
        Format: DDMMYY-productos-plataforma.png
        Example: 010725-blubonicPeroxido+GearRevivex-amazon.png
        
        Args:
            filename: Image filename
            
        Returns:
            Dictionary with metadata
        """
        metadata = {
            "date": "",
            "platform": "",
            "type": "product_image",
            "filename": filename
        }
        
        # Extract date (DDMMYY)
        date_match = re.match(r"^(\d{6})-", filename)
        if date_match:
            date_str = date_match.group(1)
            try:
                day = int(date_str[:2])
                month = int(date_str[2:4])
                year = int(date_str[4:6]) + 2000
                metadata["date"] = f"{year:04d}-{month:02d}-{day:02d}"
                metadata["date_raw"] = date_str
            except ValueError:
                metadata["date"] = date_str
        
        # Extract platform (amazon, ebay, etc.)
        platform_match = re.search(r"-(amazon|ebay|mercadolibre)\.png$", filename, re.IGNORECASE)
        if platform_match:
            metadata["platform"] = platform_match.group(1).lower()
        
        # Extract products (separated by +)
        products_match = re.search(r"-(.+?)-(amazon|ebay|mercadolibre)\.png$", filename, re.IGNORECASE)
        if products_match:
            products_str = products_match.group(1)
            # Split by + and clean
            products = [p.strip() for p in products_str.split('+') if p.strip()]
            # ChromaDB only accepts str, int, float, bool - not lists
            metadata["product_names"] = ", ".join(products)
        
        return metadata

    def extract_products_from_text(self, text: str) -> List[Dict[str, str]]:
        """
        Extract individual product information from OCR text.
        
        Args:
            text: OCR extracted text
            
        Returns:
            List of product dictionaries
        """
        products = []
        
        # Split by common delimiters
        lines = text.split('\n')
        
        current_product = {}
        for line in lines:
            line = line.strip()
            if not line:
                if current_product:
                    products.append(current_product)
                    current_product = {}
                continue
            
            # Look for price patterns (US$, USD, $)
            price_match = re.search(r'(?:US\$|USD|uss)\s*(\d+\.?\d*)', line, re.IGNORECASE)
            if price_match:
                current_product['price'] = f"${price_match.group(1)}"
            
            # Look for delivery dates
            delivery_match = re.search(r'Entregado el (\d+ de \w+)', line, re.IGNORECASE)
            if delivery_match:
                current_product['delivery_date'] = delivery_match.group(1)
            
            # Look for seller
            seller_match = re.search(r'Vendido por:\s*(.+)', line, re.IGNORECASE)
            if seller_match:
                current_product['seller'] = seller_match.group(1).strip()
            
            # Accumulate product description
            if 'description' not in current_product:
                current_product['description'] = line
            elif len(line) > 20:  # Likely part of product name
                current_product['description'] += ' ' + line
        
        # Add last product
        if current_product:
            products.append(current_product)
        
        return products

    def process_image(self, image_path: Path) -> Tuple[str, Dict[str, str]]:
        """
        Process a single image file using OCR.
        
        Args:
            image_path: Path to image file
            
        Returns:
            Tuple of (extracted_text, metadata)
        """
        try:
            logger.info(f"Processing image with OCR: {image_path}")

            # Load image
            image = Image.open(str(image_path))
            
            # Perform OCR (Spanish + English)
            text = pytesseract.image_to_string(image, lang='spa+eng')
            
            logger.info(f"OCR extracted {len(text)} characters from {image_path.name}")

            # Extract metadata from filename
            metadata = self.extract_metadata_from_filename(image_path.name)
            metadata["file_path"] = str(image_path)
            
            # Extract products from text
            products_info = self.extract_products_from_text(text)
            if products_info:
                metadata["extracted_products"] = len(products_info)
            
            # Create summary
            summary_parts = []
            if metadata.get("date"):
                summary_parts.append(f"Fecha: {metadata['date']}")
            if metadata.get("product_names"):
                summary_parts.append(f"Productos: {metadata['product_names']}")
            if metadata.get("platform"):
                summary_parts.append(f"Plataforma: {metadata['platform']}")
            
            metadata["summary"] = " | ".join(summary_parts)

            logger.debug(f"Metadata: {metadata}")

            return text, metadata

        except Exception as e:
            logger.error(f"Error processing image {image_path}: {e}")
            raise

    def create_documents(self, image_path: Path) -> List[Document]:
        """
        Create LangChain documents from an image file.
        
        Args:
            image_path: Path to image file
            
        Returns:
            List of Document objects with metadata
        """
        # Process image
        text, metadata = self.process_image(image_path)

        # Update type for consistency with query.py
        metadata["type"] = "product_image"
        
        # Format products info as text for LLM
        products_info = self.extract_products_from_text(text)
        if products_info:
            products_lines = []
            for i, prod in enumerate(products_info, 1):
                line_parts = []
                if 'description' in prod:
                    line_parts.append(f"{prod['description']}")
                if 'price' in prod:
                    line_parts.append(f"Precio: {prod['price']}")
                if 'delivery_date' in prod:
                    line_parts.append(f"Entrega: {prod['delivery_date']}")
                if 'seller' in prod:
                    line_parts.append(f"Vendedor: {prod['seller']}")
                if line_parts:
                    products_lines.append(" | ".join(line_parts))
            
            if products_lines:
                metadata["products_text"] = "\n".join(products_lines)

        # Prepend metadata header for better embedding
        header_parts = []
        if metadata.get("date"):
            header_parts.append(f"FECHA: {metadata['date']}")
        if metadata.get("product_names"):
            header_parts.append(f"PRODUCTOS: {metadata['product_names']}")
        if metadata.get("platform"):
            header_parts.append(f"PLATAFORMA: {metadata['platform']}")
        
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

        logger.info(f"Created {len(documents)} document chunks from {image_path.name}")

        return documents

    def process_directory(self, directory: Path) -> List[Document]:
        """
        Process all image files in a directory.
        
        Args:
            directory: Directory containing image files
            
        Returns:
            List of all documents from all images
        """
        all_documents = []
        
        # Find all PNG images
        image_files = list(directory.glob("*.png"))
        image_files.extend(directory.glob("*.jpg"))
        image_files.extend(directory.glob("*.jpeg"))

        logger.info(f"Found {len(image_files)} image files in {directory}")

        for image_file in image_files:
            try:
                documents = self.create_documents(image_file)
                all_documents.extend(documents)
            except Exception as e:
                logger.error(f"Failed to process {image_file}: {e}")
                continue

        logger.info(f"Processed {len(image_files)} images into {len(all_documents)} document chunks")

        return all_documents
