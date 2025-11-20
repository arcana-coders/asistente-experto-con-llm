"""Query the RAG system using different LLMs."""

import logging
import argparse
import sys
import re
from typing import List, Optional
from colorama import Fore, Style, init as colorama_init
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.documents import Document

from src.config import get_config
from src.database import VectorDatabase

# Initialize colorama
colorama_init(autoreset=True)

# Configure logging
logging.basicConfig(
    level=logging.WARNING,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


# Spanish RAG prompt template
SPANISH_RAG_PROMPT = """Eres un asistente útil que ayuda a consultar información sobre pedidos y envíos DHL y productos disponibles.

Usa la siguiente información para responder la pregunta del usuario de manera clara y concisa.

Contexto:
{context}

Pregunta: {input}

Instrucciones:
- Responde en español de manera clara y concisa
- El contexto puede incluir DOS TIPOS de información:
  1. ENVÍOS DHL: Productos que ya fueron enviados o están en proceso (tienen Guía DHL, Estado, Destinatario)
  2. PRODUCTOS DISPONIBLES: Información de productos en Amazon (tienen Precio, Fecha de entrega estimada, Vendedor)
- Proporciona primero un resumen conversacional que INTEGRE ambos tipos de información
- Cuando menciones productos de Amazon, indica el precio y fecha de entrega estimada
- Cuando menciones envíos DHL, indica el estado y destinatario
- Lista la información de forma sencilla con viñetas si hay múltiples resultados
- Menciona que todos los envíos se realizan desde CAPALSA
- Si la información no está en el contexto, di que no tienes esa información

IMPORTANTE - Estados de envío DHL:
- DONE: El producto ya fue enviado y entregado al cliente
- RETRASADO: El producto NO se ha comprado en USA ni enviado al cliente (está retrasado)
- PEDIDO: El producto ya se pidió en USA, estamos esperando recibirlo para enviarlo al cliente
- CANCELADO: El pedido fue cancelado

IMPORTANTE - Productos disponibles:
- La información viene de capturas de pantalla de Amazon
- Incluye precios, fechas de entrega y vendedores
- Usa estas fechas para correlacionar con los envíos (±2 meses)

Respuesta:"""


class RAGQueryEngine:
    """Query engine for the RAG system."""

    def __init__(self, llm_name: str = None):
        """
        Initialize query engine.

        Args:
            llm_name: Name of LLM to use (llama3.1:8b, mistral:7b, qwen3:4b, gemini, etc.)
                      If None, uses default from config
        """
        self.config = get_config()
        
        # Use default LLM from config if not specified
        if llm_name is None:
            llm_name = self.config.default_llm
        
        self.llm_name = llm_name

        # Load vector database
        print(f"{Fore.CYAN}[*] Loading vector database...")
        self.db = VectorDatabase()
        self.db.load_collection()

        doc_count = self.db.get_collection_count()
        print(f"{Fore.GREEN}[OK] Loaded {doc_count} documents from ChromaDB\n")

        # Initialize LLM
        print(f"{Fore.CYAN}[*] Initializing LLM: {llm_name}")
        self.llm = self._create_llm(llm_name)
        print(f"{Fore.GREEN}[OK] LLM ready\n")

        # Create prompt template (LCEL-compatible)
        self.prompt = ChatPromptTemplate.from_template(SPANISH_RAG_PROMPT)

        # Create retriever (avoid deprecated RetrievalQA APIs)
        self.retriever = self.db.get_vectorstore().as_retriever(
            search_kwargs={"k": self.config.top_k}
        )

    def _filter_by_date_range(self, documents: List[Document], reference_date: str = None, months: int = 2) -> List[Document]:
        """
        Filter documents by date range (±months from reference date).

        Args:
            documents: List of documents to filter
            reference_date: Reference date in YYYY-MM-DD format (defaults to today)
            months: Number of months to extend range in each direction

        Returns:
            Filtered list of documents
        """
        from datetime import datetime, timedelta
        
        if reference_date:
            try:
                ref_dt = datetime.strptime(reference_date, "%Y-%m-%d")
            except ValueError:
                ref_dt = datetime.now()
        else:
            ref_dt = datetime.now()
        
        # Calculate date range
        delta = timedelta(days=months * 30)  # Approximate month as 30 days
        start_date = ref_dt - delta
        end_date = ref_dt + delta
        
        filtered = []
        for doc in documents:
            doc_date_str = doc.metadata.get("date")
            if not doc_date_str:
                continue
            
            try:
                doc_date = datetime.strptime(doc_date_str, "%Y-%m-%d")
                if start_date <= doc_date <= end_date:
                    filtered.append(doc)
            except ValueError:
                # If date parsing fails, include document
                filtered.append(doc)
        
        return filtered

    def _create_llm(self, llm_name: str):
        """
        Create LLM instance based on name.

        Args:
            llm_name: Name of LLM

        Returns:
            LLM instance
        """
        if llm_name == "gemini":
            if not self.config.gemini_api_key:
                raise ValueError("GEMINI_API_KEY not found in environment variables")

            # Use custom wrapper instead of langchain-google-genai to avoid dependency conflicts
            from src.gemini_wrapper import GeminiWrapper

            return GeminiWrapper(
                model=self.config.gemini_model,
                api_key=self.config.gemini_api_key,
                temperature=self.config.gemini_temperature
            )
        else:
            # Ollama models
            return ChatOllama(
                model=llm_name,
                base_url=self.config.ollama_base_url,
                temperature=self.config.query_temperature
            )

    def query(self, question: str, show_sources: bool = True, filter_date: str = None, date_range_months: int = 2) -> str:
        """
        Query the RAG system.

        Args:
            question: User question
            show_sources: Whether to show source documents
            filter_date: Optional reference date (YYYY-MM-DD) for filtering results within ±date_range_months
            date_range_months: Number of months to extend range in each direction (default: 2)

        Returns:
            Answer string
        """
        print(f"{Fore.CYAN}[*] Searching for relevant information...")

        # Prefer exact metadata lookup for tracking-number queries
        q_digits = "".join(ch for ch in question if ch.isdigit())
        source_docs = []
        if 10 <= len(q_digits) <= 12:
            try:
                exact = self.db.search_by_tracking_number(q_digits)
                if exact:
                    source_docs = exact
            except Exception:
                source_docs = []

        # Try ASIN search if query contains ASIN pattern (B followed by 9 alphanumeric chars)
        if not source_docs:
            asin_pattern = re.search(r"\b(B[0-9A-Z]{9})\b", question, re.IGNORECASE)
            if asin_pattern:
                asin = asin_pattern.group(1).upper()
                try:
                    asin_docs = self.db.search_by_asin(asin)
                    if asin_docs:
                        source_docs = asin_docs
                        print(f"{Fore.GREEN}[OK] Found exact match for ASIN: {asin}")
                except Exception:
                    pass

        # Try recipient search if query contains name-like patterns
        if not source_docs:
            # Look for capitalized words (likely names)
            name_pattern = re.search(r"\b([A-ZÁÉÍÓÚÑ][a-záéíóúñ]+(?:\s+[A-ZÁÉÍÓÚÑ][a-záéíóúñ]+)+)\b", question)
            if name_pattern:
                try:
                    recipient_docs = self.db.search_by_recipient(name_pattern.group(1))
                    if recipient_docs:
                        source_docs = recipient_docs
                except Exception:
                    pass

        # If no exact hits, fall back to vector retriever
        if not source_docs:
            try:
                source_docs = self.retriever.get_relevant_documents(question)
            except Exception:
                source_docs = self.retriever.invoke(question)

        # Apply date filtering if requested
        if filter_date:
            original_count = len(source_docs)
            source_docs = self._filter_by_date_range(source_docs, filter_date, date_range_months)
            filtered_count = len(source_docs)
            print(f"{Fore.YELLOW}[*] Date filter applied: {filtered_count}/{original_count} documents within ±{date_range_months} months of {filter_date}")

        # Build enriched context with metadata + content
        context_parts = []
        for i, doc in enumerate(source_docs, 1):
            meta = doc.metadata
            doc_type = meta.get("type", "unknown")
            
            # Build structured metadata block based on document type
            meta_lines = [f"--- Documento {i} ---"]
            
            if doc_type in ["product_image", "product_info"]:
                # Product information from Amazon screenshots
                meta_lines.append(f"Tipo: PRODUCTO DISPONIBLE (Amazon)")
                if meta.get("filename"):
                    meta_lines.append(f"Imagen: {meta['filename']}")
                if meta.get("date"):
                    meta_lines.append(f"Fecha captura: {meta['date']}")
                if meta.get("products_text"):
                    meta_lines.append(f"Productos encontrados:\n{meta['products_text']}")
            else:
                # Shipment information from DHL PDFs
                meta_lines.append(f"Tipo: ENVÍO DHL")
                if meta.get("product_name"):
                    meta_lines.append(f"Producto: {meta['product_name']}")
                if meta.get("asin"):
                    meta_lines.append(f"ASIN: {meta['asin']}")
                if meta.get("tracking_number"):
                    meta_lines.append(f"Guía: {meta['tracking_number']}")
                if meta.get("status"):
                    meta_lines.append(f"Estado: {meta['status']}")
                if meta.get("date"):
                    meta_lines.append(f"Fecha: {meta['date']}")
                if meta.get("recipient"):
                    meta_lines.append(f"Destinatario: {meta['recipient']}")
                if meta.get("address"):
                    meta_lines.append(f"Dirección: {meta['address']}")
                if meta.get("city"):
                    meta_lines.append(f"Ciudad: {meta['city']}")
                if meta.get("state"):
                    meta_lines.append(f"Estado: {meta['state']}")
            
            meta_lines.append(f"\nContenido:\n{doc.page_content}")
            context_parts.append("\n".join(meta_lines))
        
        context_text = "\n\n".join(context_parts)

        # Build prompt messages and invoke LLM
        prompt_value = self.prompt.invoke({"context": context_text, "input": question})
        try:
            result_msg = self.llm.invoke(prompt_value)
            answer = getattr(result_msg, "content", str(result_msg))
        except Exception as e:
            # Graceful fallback when LLM (e.g., Ollama model) is missing
            logger.error(f"LLM invocation failed: {e}")
            print(f"{Fore.RED}[ERROR] No se pudo invocar el LLM: {e}")
            print(f"{Fore.YELLOW}Sugerencia: si usas Ollama, instala el modelo con: 'ollama pull {self.llm_name}'")
            # Provide a concise synthesized answer from sources
            meta_bits = []
            for doc in source_docs[:3]:
                m = doc.metadata
                bits = []
                if m.get("tracking_number"): bits.append(f"Guía {m['tracking_number']}")
                if m.get("product_name"): bits.append(m['product_name'])
                if m.get("asin"): bits.append(f"ASIN {m['asin']}")
                if m.get("status"): bits.append(f"Estado {m['status']}")
                if m.get("date"): bits.append(f"Fecha {m['date']}")
                meta_bits.append(" | ".join(bits))
            fallback = "\n".join(f"- {b}" for b in meta_bits) if meta_bits else "(No se encontraron documentos relevantes)"
            answer = (
                "No fue posible generar respuesta con el LLM.\n"
                "Información relevante encontrada en la base: \n"
                f"{fallback}"
            )

        print(f"\n{Fore.LIGHTBLACK_EX}{'='*120}")
        print(f"{Fore.LIGHTBLACK_EX}Respuesta del LLM:")
        print(f"{Fore.LIGHTBLACK_EX}{'='*120}")
        print(f"{Fore.WHITE}{answer}")
        print(f"{Fore.LIGHTBLACK_EX}{'='*120}\n")
        
        # Display structured table with orange border
        if source_docs:
            self._display_llm_results_table(source_docs)

        if show_sources and source_docs:
            self._display_sources(source_docs)

        return answer

    def change_llm(self, llm_name: str):
        """
        Change the LLM being used.

        Args:
            llm_name: Name of new LLM to use
        """
        print(f"{Fore.CYAN}[*] Switching to {llm_name}...")
        self.llm_name = llm_name
        self.llm = self._create_llm(llm_name)

        # Recreate retriever reference (vectorstore unchanged but keep symmetry)
        self.retriever = self.db.get_vectorstore().as_retriever(
            search_kwargs={"k": self.config.top_k}
        )
        print(f"{Fore.GREEN}[OK] Switched to {llm_name}\n")

    def _display_sources(self, documents: List[Document]):
        """
        Display source documents in table format.

        Args:
            documents: List of source documents
        """
        print(f"\n{Fore.CYAN}[*] Fuentes ({len(documents)} documentos):")
        print(f"{Fore.CYAN}{'='*140}")
        
        # Separate documents by type
        def is_product_image(doc):
            meta = doc.metadata
            doc_type = meta.get("type", "")
            filename = meta.get("filename", "")
            # Check if it's explicitly a product image or has image extension
            return doc_type in ["product_image", "product_info"] or filename.endswith(('.png', '.jpg', '.jpeg'))
        
        shipments = [doc for doc in documents if not is_product_image(doc)]
        products = [doc for doc in documents if is_product_image(doc)]
        
        if shipments:
            print(f"\n{Fore.CYAN}ENVÍOS DHL:")
            # Table header
            header = f"{Fore.YELLOW}{'#':<3} {'Producto':<20} {'ASIN':<12} {'Guía':<12} {'Estado':<12} {'Fecha':<12} {'Archivo':<30}"
            print(header)
            print(f"{Fore.CYAN}{'-'*120}")
            
            # Deduplicate by tracking number or filename
            seen = set()
            unique_shipments = []
            for doc in shipments:
                key = doc.metadata.get('tracking_number') or doc.metadata.get('filename', '')
                if key and key not in seen:
                    seen.add(key)
                    unique_shipments.append(doc)
            
            # Table rows
            for i, doc in enumerate(unique_shipments, 1):
                metadata = doc.metadata
                
                # Extract fields with defaults
                num = f"{i:<3}"
                product = (metadata.get('product_name', 'N/A')[:18] + '..') if len(metadata.get('product_name', '')) > 20 else metadata.get('product_name', 'N/A')
                product = f"{product:<20}"
                asin = f"{metadata.get('asin', 'N/A'):<12}"
                tracking = f"{metadata.get('tracking_number', 'N/A'):<12}"
                
                # Color-code status
                status_raw = metadata.get('status', 'N/A')
                if status_raw == 'Done':
                    status = f"{Fore.GREEN}{status_raw:<12}{Style.RESET_ALL}"
                elif status_raw == 'RETRASADO':
                    status = f"{Fore.YELLOW}{status_raw:<12}{Style.RESET_ALL}"
                elif status_raw == 'PEDIDO':
                    status = f"{Fore.YELLOW}{status_raw:<12}{Style.RESET_ALL}"
                elif status_raw == 'CANCELADO':
                    status = f"{Fore.MAGENTA}{status_raw:<12}{Style.RESET_ALL}"
                else:
                    status = f"{status_raw:<12}"
                
                date = f"{metadata.get('date', 'N/A'):<12}"
                filename = metadata.get('filename', 'Unknown')
                filename_short = (filename[:28] + '..') if len(filename) > 30 else filename
                filename_display = f"{filename_short:<30}"
                
                row = f"{Fore.WHITE}{num}{product}{asin}{tracking}{status}{date}{filename_display}"
                print(row)
        
        if products:
            print(f"\n{Fore.CYAN}PRODUCTOS DISPONIBLES (Amazon):")
            # Table header for products
            header = f"{Fore.YELLOW}{'#':<3} {'Archivo':<35} {'Fecha':<12} {'Info':<70}"
            print(header)
            print(f"{Fore.CYAN}{'-'*120}")
            
            # Deduplicate by filename
            seen = set()
            unique_products = []
            for doc in products:
                filename = doc.metadata.get('filename', '')
                if filename and filename not in seen:
                    seen.add(filename)
                    unique_products.append(doc)
            
            # Table rows
            for i, doc in enumerate(unique_products, 1):
                metadata = doc.metadata
                
                num = f"{i:<3}"
                filename = metadata.get('filename', 'Unknown')
                filename_short = (filename[:33] + '..') if len(filename) > 35 else filename
                filename_display = f"{filename_short:<35}"
                
                date = f"{metadata.get('date', 'N/A'):<12}"
                
                # Extract product info from products_text
                info = metadata.get('products_text', 'N/A')
                info_short = (info[:68] + '..') if len(info) > 70 else info
                info_display = f"{info_short:<70}"
                
                row = f"{Fore.WHITE}{num}{filename_display}{date}{info_display}"
                print(row)
        
        print(f"{Fore.CYAN}{'='*140}\n")
        
        # Legend
        print(f"{Fore.CYAN}Estados:")
        print(f"  {Fore.GREEN}DONE{Style.RESET_ALL}      = Ya enviado y entregado al cliente")
        print(f"  {Fore.YELLOW}RETRASADO{Style.RESET_ALL} = NO comprado en USA, no enviado (retrasado)")
        print(f"  {Fore.YELLOW}PEDIDO{Style.RESET_ALL}    = Ya pedido en USA, esperando para enviar al cliente")
        print(f"  {Fore.MAGENTA}CANCELADO{Style.RESET_ALL} = Pedido cancelado")
        print()

    def _display_llm_results_table(self, documents: List[Document]):
        """
        Display LLM results in table format with orange border.

        Args:
            documents: List of source documents
        """
        print(f"\n{Fore.GREEN}[*] Detalle de resultados:")
        print(f"{Fore.GREEN}{'='*140}")
        
        # Separate documents by type
        def is_product_image(doc):
            meta = doc.metadata
            doc_type = meta.get("type", "")
            filename = meta.get("filename", "")
            # Check if it's explicitly a product image or has image extension
            return doc_type in ["product_image", "product_info"] or filename.endswith(('.png', '.jpg', '.jpeg'))
        
        shipments = [doc for doc in documents if not is_product_image(doc)]
        products = [doc for doc in documents if is_product_image(doc)]
        
        if shipments:
            print(f"\n{Fore.GREEN}ENVÍOS DHL:")
            # Expanded table header with destination info
            header = (f"{Fore.CYAN}{'#':<3} {'Origen':<10} {'Producto':<18} {'ASIN':<12} "
                      f"{'Guía':<12} {'Estado':<12} {'Fecha':<12} {'Destinatario':<25} {'Dirección':<30}")
            print(header)
            print(f"{Fore.GREEN}{'-'*140}")
            
            # Deduplicate by tracking number or filename
            seen = set()
            unique_shipments = []
            for doc in shipments:
                key = doc.metadata.get('tracking_number') or doc.metadata.get('filename', '')
                if key and key not in seen:
                    seen.add(key)
                    unique_shipments.append(doc)
            
            # Table rows
            for i, doc in enumerate(unique_shipments, 1):
                metadata = doc.metadata
                
                # Extract fields with defaults
                num = f"{i:<3}"
                origin = f"{'CAPALSA':<10}"
                
                product = (metadata.get('product_name', 'N/A')[:16] + '..') if len(metadata.get('product_name', '')) > 18 else metadata.get('product_name', 'N/A')
                product = f"{product:<18}"
                
                asin = f"{metadata.get('asin', 'N/A'):<12}"
                tracking = f"{metadata.get('tracking_number', 'N/A'):<12}"
                
                # Color-code status
                status_raw = metadata.get('status', 'N/A')
                if status_raw == 'Done':
                    status = f"{Fore.GREEN}{status_raw:<12}{Style.RESET_ALL}"
                elif status_raw == 'RETRASADO':
                    status = f"{Fore.YELLOW}{status_raw:<12}{Style.RESET_ALL}"
                elif status_raw == 'PEDIDO':
                    status = f"{Fore.YELLOW}{status_raw:<12}{Style.RESET_ALL}"
                elif status_raw == 'CANCELADO':
                    status = f"{Fore.MAGENTA}{status_raw:<12}{Style.RESET_ALL}"
                else:
                    status = f"{status_raw:<12}"
                
                date = f"{metadata.get('date', 'N/A'):<12}"
                
                recipient = (metadata.get('recipient', 'N/A')[:23] + '..') if len(metadata.get('recipient', '')) > 25 else metadata.get('recipient', 'N/A')
                recipient = f"{recipient:<25}"
                
                # Build address from available fields
                address_parts = []
                if metadata.get('address'):
                    address_parts.append(metadata['address'])
                if metadata.get('city'):
                    address_parts.append(metadata['city'])
                if metadata.get('state'):
                    address_parts.append(metadata['state'])
                
                full_address = ', '.join(address_parts) if address_parts else 'N/A'
                address_display = (full_address[:28] + '..') if len(full_address) > 30 else full_address
                address_display = f"{address_display:<30}"
                
                row = f"{Fore.WHITE}{num}{origin}{product}{asin}{tracking}{status}{date}{recipient}{address_display}"
                print(row)
        
        if products:
            print(f"\n{Fore.GREEN}PRODUCTOS DISPONIBLES (Amazon):")
            # Table header for products
            header = f"{Fore.CYAN}{'#':<3} {'Archivo':<35} {'Fecha':<12} {'Info':<70}"
            print(header)
            print(f"{Fore.GREEN}{'-'*120}")
            
            # Deduplicate by filename
            seen = set()
            unique_products = []
            for doc in products:
                filename = doc.metadata.get('filename', '')
                if filename and filename not in seen:
                    seen.add(filename)
                    unique_products.append(doc)
            
            # Table rows
            for i, doc in enumerate(unique_products, 1):
                metadata = doc.metadata
                
                num = f"{i:<3}"
                filename = metadata.get('filename', 'Unknown')
                filename_short = (filename[:33] + '..') if len(filename) > 35 else filename
                filename_display = f"{filename_short:<35}"
                
                date = f"{metadata.get('date', 'N/A'):<12}"
                
                # Extract product info from products_text
                info = metadata.get('products_text', 'N/A')
                info_short = (info[:68] + '..') if len(info) > 70 else info
                info_display = f"{info_short:<70}"
                
                row = f"{Fore.WHITE}{num}{filename_display}{date}{info_display}"
                print(row)
        
        print(f"{Fore.GREEN}{'='*140}\n")

    def search_only(self, query: str) -> List[Document]:
        """
        Search for relevant documents without LLM generation.

        Args:
            query: Search query

        Returns:
            List of relevant documents
        """
        print(f"{Fore.CYAN}[*] Searching for: {query}\n")

        # If the query looks like a tracking/AWB number, try exact metadata lookup first
        tn = query.strip()
        tn_digits = "".join(ch for ch in tn if ch.isdigit())
        exact_docs: List[Document] = []
        if 10 <= len(tn_digits) <= 12:
            try:
                exact_docs = self.db.search_by_tracking_number(tn_digits)
            except Exception:
                exact_docs = []

        # Try ASIN search if query contains ASIN pattern
        if not exact_docs:
            asin_pattern = re.search(r"\b(B[0-9A-Z]{9})\b", query, re.IGNORECASE)
            if asin_pattern:
                asin = asin_pattern.group(1).upper()
                try:
                    asin_docs = self.db.search_by_asin(asin)
                    if asin_docs:
                        exact_docs = asin_docs
                        print(f"{Fore.GREEN}[OK] Found exact match for ASIN: {asin}\n")
                except Exception:
                    pass

        if exact_docs:
            results = [(doc, 1.0) for doc in exact_docs]
        else:
            results = self.db.search_with_scores(query)

        # Display in table format
        self._display_sources([doc for doc, _ in results])

        return [doc for doc, _ in results]


def interactive_mode(initial_llm: str = None):
    """
    Run interactive query mode.

    Args:
        initial_llm: Initial LLM to use (if None, will prompt user)
    """
    print(f"\n{Fore.CYAN}{'='*60}")
    print(f"{Fore.CYAN}Capalsa RAG - Modo Consulta Interactivo")
    print(f"{Fore.CYAN}{'='*60}\n")

    # Get config
    config = get_config()
    available_llms = config.get_all_llm_options()

    # Initialize query engine with first LLM
    if initial_llm:
        current_llm = initial_llm
    else:
        current_llm = available_llms[0] if available_llms else "llama3.2"

    try:
        engine = RAGQueryEngine(current_llm)
    except Exception as e:
        print(f"{Fore.RED}[ERROR] Error initializing query engine: {e}")
        return

    print(f"{Fore.GREEN}Sistema listo!")
    print(f"{Fore.WHITE}Comandos: 'salir' o Ctrl+C para terminar\n")

    while True:
        try:
            # Get user question
            print(f"{Fore.CYAN}{'-'*60}")
            question = input(f"{Fore.CYAN}Pregunta: {Style.RESET_ALL}")

            # Check for exit commands
            if question.lower() in ["salir", "exit", "quit", "q"]:
                print(f"\n{Fore.GREEN}Hasta luego!")
                break

            # Skip empty questions
            if not question.strip():
                continue

            # Show LLM selection menu
            print(f"\n{Fore.YELLOW}Selecciona el LLM para responder:")
            for i, llm in enumerate(available_llms, 1):
                indicator = f" (actual)" if llm == current_llm else ""
                print(f"  {i}. {llm}{indicator}")

            # Get LLM choice
            try:
                choice_input = input(f"{Fore.YELLOW}Con cual respondo? (1-{len(available_llms)}, Enter=usar actual): {Style.RESET_ALL}")

                # If empty, use current LLM
                if not choice_input.strip():
                    selected_llm = current_llm
                else:
                    choice = int(choice_input)
                    if 1 <= choice <= len(available_llms):
                        selected_llm = available_llms[choice - 1]
                    else:
                        print(f"{Fore.RED}[ERROR] Opcion invalida, usando {current_llm}\n")
                        selected_llm = current_llm

                # Change LLM if different
                if selected_llm != current_llm:
                    engine.change_llm(selected_llm)
                    current_llm = selected_llm

                # Execute query
                engine.query(question)

            except ValueError:
                print(f"{Fore.RED}[ERROR] Opcion invalida, usando {current_llm}\n")
                engine.query(question)

        except KeyboardInterrupt:
            print(f"\n\n{Fore.GREEN}Hasta luego!")
            break
        except Exception as e:
            print(f"{Fore.RED}[ERROR] Error: {e}\n")
            logger.exception("Query failed")


def main():
    """Main entry point for query script."""
    parser = argparse.ArgumentParser(
        description="Query DHL shipment information using RAG"
    )

    parser.add_argument(
        "--llm",
        type=str,
        default=None,
        help="LLM to use (llama3.2, mistral, qwen2.5, gemma2, gemini)"
    )

    parser.add_argument(
        "--query",
        type=str,
        help="Single query to execute (otherwise interactive mode)"
    )

    parser.add_argument(
        "--search-only",
        action="store_true",
        help="Only search, don't generate answer"
    )

    parser.add_argument(
        "--no-sources",
        action="store_true",
        help="Don't show source documents"
    )

    parser.add_argument(
        "--config",
        type=str,
        default="config.yaml",
        help="Path to configuration file"
    )

    args = parser.parse_args()

    # Get configuration
    config = get_config(args.config)

    # Select LLM
    llm_name = args.llm
    if llm_name is None:
        # Show available LLMs
        available_llms = config.get_all_llm_options()

        print(f"\n{Fore.CYAN}Selecciona un LLM:")
        for i, llm in enumerate(available_llms, 1):
            print(f"  {i}. {llm}")

        try:
            choice = int(input(f"\n{Fore.CYAN}Opción (1-{len(available_llms)}): {Style.RESET_ALL}"))
            if 1 <= choice <= len(available_llms):
                llm_name = available_llms[choice - 1]
            else:
                print(f"{Fore.RED}Opción inválida")
                return
        except (ValueError, KeyboardInterrupt):
            print(f"\n{Fore.RED}[ERROR] Opcion invalida")
            return

    # Single query mode
    if args.query:
        try:
            engine = RAGQueryEngine(llm_name)

            if args.search_only:
                engine.search_only(args.query)
            else:
                engine.query(args.query, show_sources=not args.no_sources)

        except Exception as e:
            print(f"{Fore.RED}[ERROR] Error: {e}")
            logger.exception("Query failed")
            sys.exit(1)
    else:
        # Interactive mode
        interactive_mode(llm_name)


if __name__ == "__main__":
    main()
