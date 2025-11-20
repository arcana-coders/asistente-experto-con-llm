"""Script para limpiar documentos de imagen antiguos y re-ingerir."""
from src.database import VectorDatabase
from src.config import get_config

print("Eliminando documentos de imagen antiguos...")
config = get_config()
db = VectorDatabase()
db.load_collection(config.collection_name)

vs = db.vectorstore
col = vs._collection

# Get all image documents (old types)
old_images = col.get(
    where={
        "$or": [
            {"type": "product_image"},
            {"type": "product_info"}
        ]
    },
    include=["metadatas"]
)

if old_images['ids']:
    print(f"Encontrados {len(old_images['ids'])} documentos de imagen para eliminar")
    col.delete(ids=old_images['ids'])
    print(f"✓ Eliminados {len(old_images['ids'])} documentos")
else:
    print("No se encontraron documentos de imagen para eliminar")

# Verify
remaining = db.get_collection_count()
print(f"\nDocumentos restantes: {remaining}")
print("\nAhora ejecuta: python ingest_images.py")
