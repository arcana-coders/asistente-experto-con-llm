"""Check if Ebay image was processed correctly."""

from src.database import VectorDatabase
from src.config import get_config

def check_ebay_image():
    """Check if the Ebay image is in the database with correct metadata."""
    config = get_config()
    db = VectorDatabase()
    db.load_collection()

    # Get all documents from collection
    collection = db.client.get_collection(config.collection_name)
    results = collection.get(include=["documents", "metadatas"])

    # Look for Ebay images
    ebay_docs = []
    for doc_text, meta in zip(results.get("documents", []) or [], results.get("metadatas", []) or []):
        filename = (meta or {}).get("filename", "")
        platform = (meta or {}).get("platform", "")
        doc_type = (meta or {}).get("type", "")

        if "ebay" in filename.lower() or platform == "ebay":
            ebay_docs.append({
                "filename": filename,
                "platform": platform,
                "type": doc_type,
                "date": (meta or {}).get("date", ""),
                "product_names": (meta or {}).get("product_names", ""),
                "products_text": (meta or {}).get("products_text", "")[:100] if (meta or {}).get("products_text") else ""
            })

    if ebay_docs:
        print(f"\n[OK] Encontradas {len(ebay_docs)} imagenes de Ebay en la base de datos:")
        for i, doc in enumerate(ebay_docs, 1):
            print(f"\n{i}. {doc['filename']}")
            print(f"   Plataforma: {doc['platform']}")
            print(f"   Tipo: {doc['type']}")
            print(f"   Fecha: {doc['date']}")
            print(f"   Productos: {doc['product_names']}")
            if doc['products_text']:
                print(f"   Info extractada: {doc['products_text']}...")
    else:
        print("\n[ERROR] No se encontraron imagenes de Ebay en la base de datos")
        print("\nVerificando todas las imágenes de productos...")

        # Show all product images
        product_images = []
        for doc_text, meta in zip(results.get("documents", []) or [], results.get("metadatas", []) or []):
            doc_type = (meta or {}).get("type", "")
            if doc_type in ["product_image", "product_info"]:
                filename = (meta or {}).get("filename", "")
                if filename:
                    product_images.append(filename)

        if product_images:
            unique_images = sorted(set(product_images))
            print(f"\nTotal de imágenes de productos: {len(unique_images)}")
            ebay_in_list = [img for img in unique_images if "ebay" in img.lower()]
            if ebay_in_list:
                print(f"Imágenes que contienen 'ebay' en el nombre: {ebay_in_list}")

if __name__ == "__main__":
    check_ebay_image()
