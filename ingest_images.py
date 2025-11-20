"""
Script to ingest product images from info-productos folder into ChromaDB.
"""
from pathlib import Path
from colorama import init, Fore
from src.config import Config
from src.database import VectorDatabase
from src.image_processor import ImageProcessor

init(autoreset=True)

def main():
    """Main ingestion function for product images."""
    print(f"{Fore.CYAN}{'='*60}")
    print(f"{Fore.CYAN}Product Image Ingestion - CAPALSA RAG")
    print(f"{Fore.CYAN}{'='*60}\n")
    
    # Load configuration
    config = Config()
    
    # Initialize components
    print(f"{Fore.CYAN}[*] Initializing database...")
    db = VectorDatabase()  # Uses default config.chromadb_dir
    db.load_collection(config.collection_name)  # Load existing collection
    print(f"{Fore.GREEN}[OK] Database initialized\n")
    
    print(f"{Fore.CYAN}[*] Initializing image processor...")
    processor = ImageProcessor()
    print(f"{Fore.GREEN}[OK] Image processor ready\n")
    
    # Get images from info-productos folder
    image_folder = Path("info-productos")
    if not image_folder.exists():
        print(f"{Fore.RED}[ERROR] Folder 'info-productos' not found!")
        return
    
    # Supported image extensions
    extensions = [".png", ".jpg", ".jpeg", ".bmp", ".gif", ".tiff"]
    image_files = []
    for ext in extensions:
        image_files.extend(image_folder.glob(f"*{ext}"))
        image_files.extend(image_folder.glob(f"*{ext.upper()}"))
    
    if not image_files:
        print(f"{Fore.YELLOW}[WARNING] No images found in 'info-productos' folder")
        return
    
    print(f"{Fore.CYAN}[*] Found {len(image_files)} images to process\n")
    
    # Process each image
    all_documents = []
    success_count = 0
    error_count = 0
    
    for i, image_path in enumerate(image_files, 1):
        print(f"{Fore.CYAN}[{i}/{len(image_files)}] Processing: {image_path.name}")
        
        try:
            documents = processor.create_documents(image_path)
            
            if documents:
                all_documents.extend(documents)
                success_count += 1
                print(f"{Fore.GREEN}  [OK] Extracted {len(documents)} document(s)")
            else:
                print(f"{Fore.YELLOW}  [WARN] No products found in image")
                error_count += 1
        
        except Exception as e:
            print(f"{Fore.RED}  [ERROR] {str(e)}")
            error_count += 1
    
    # Add documents to database
    if all_documents:
        print(f"\n{Fore.CYAN}[*] Adding {len(all_documents)} documents to database...")
        db.add_documents(all_documents)
        print(f"{Fore.GREEN}[OK] Documents added to ChromaDB")
    
    # Summary
    print(f"\n{Fore.CYAN}{'='*60}")
    print(f"{Fore.CYAN}Ingestion Summary:")
    print(f"{Fore.CYAN}{'='*60}")
    print(f"{Fore.GREEN}[OK] Successfully processed: {success_count} images")
    print(f"{Fore.RED}[ERROR] Failed: {error_count} images")
    print(f"{Fore.CYAN}Total documents created: {len(all_documents)}")
    print(f"{Fore.CYAN}{'='*60}\n")

if __name__ == "__main__":
    main()
