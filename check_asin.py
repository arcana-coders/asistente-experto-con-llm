"""Check if specific ASIN is in the database."""

from src.database import VectorDatabase
from src.config import get_config

def check_asin(asin: str):
    """Check if a specific ASIN is in the database."""
    config = get_config()
    db = VectorDatabase()
    db.load_collection()

    # Get all documents from collection
    collection = db.client.get_collection(config.collection_name)
    results = collection.get(include=["documents", "metadatas"])

    # Look for this ASIN
    asin_docs = []
    for doc_text, meta in zip(results.get("documents", []) or [], results.get("metadatas", []) or []):
        doc_asin = (meta or {}).get("asin", "")
        filename = (meta or {}).get("filename", "")

        if asin.upper() in doc_asin.upper() or asin.upper() in filename.upper():
            asin_docs.append({
                "filename": filename,
                "asin": doc_asin,
                "tracking_number": (meta or {}).get("tracking_number", ""),
                "status": (meta or {}).get("status", ""),
                "date": (meta or {}).get("date", ""),
                "product_name": (meta or {}).get("product_name", ""),
                "recipient": (meta or {}).get("recipient", ""),
                "type": (meta or {}).get("type", "")
            })

    if asin_docs:
        print(f"\n[OK] Encontrados {len(asin_docs)} documentos con ASIN {asin}:")

        # Deduplicate by filename
        seen_files = set()
        unique_docs = []
        for doc in asin_docs:
            if doc['filename'] not in seen_files:
                seen_files.add(doc['filename'])
                unique_docs.append(doc)

        print(f"Archivos unicos: {len(unique_docs)}\n")

        for i, doc in enumerate(unique_docs, 1):
            print(f"{i}. Archivo: {doc['filename']}")
            print(f"   ASIN: {doc['asin']}")
            print(f"   Producto: {doc['product_name']}")
            print(f"   Guia: {doc['tracking_number']}")
            print(f"   Estado: {doc['status']}")
            print(f"   Fecha: {doc['date']}")
            print(f"   Destinatario: {doc['recipient']}")
            print(f"   Tipo: {doc['type']}")
            print()
    else:
        print(f"\n[ERROR] No se encontraron documentos con ASIN {asin}")
        print("\nVerificando si el ASIN esta en algun filename...")

        # Check if ASIN appears anywhere in filenames
        all_files = set()
        for doc_text, meta in zip(results.get("documents", []) or [], results.get("metadatas", []) or []):
            filename = (meta or {}).get("filename", "")
            if filename and asin.upper() in filename.upper():
                all_files.add(filename)

        if all_files:
            print(f"El ASIN aparece en {len(all_files)} archivos:")
            for f in sorted(all_files):
                print(f"  - {f}")
        else:
            print("El ASIN no aparece en ningun archivo de la base de datos")

if __name__ == "__main__":
    import sys
    asin = sys.argv[1] if len(sys.argv) > 1 else "B0DF4YTB5J"
    check_asin(asin)
