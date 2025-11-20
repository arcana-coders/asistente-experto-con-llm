"""Diagnóstico de la base de datos."""
from src.database import VectorDatabase
from src.config import get_config
import json

config = get_config()
db = VectorDatabase()
db.load_collection(config.collection_name)

print(f"Total documentos: {db.get_collection_count()}\n")

# Acceder a la colección
vs = db.vectorstore
col = vs._collection

# Verificar documentos de imagen
print("=" * 60)
print("DOCUMENTOS DE IMAGEN (type=product_image):")
print("=" * 60)
result = col.get(
    where={"type": "product_image"},
    limit=5,
    include=["metadatas"]
)
print(f"Encontrados: {len(result['ids'])}")
if result['ids']:
    print("\nEjemplo de metadata:")
    print(json.dumps(result['metadatas'][0], indent=2))

# Verificar documentos de envío
print("\n" + "=" * 60)
print("DOCUMENTOS DE ENVÍO (sin type o type diferente):")
print("=" * 60)
all_docs = col.get(limit=1000, include=["metadatas"])
shipment_count = 0
image_count = 0
for meta in all_docs['metadatas']:
    if meta.get('type') == 'product_image':
        image_count += 1
    else:
        shipment_count += 1

print(f"Envíos: {shipment_count}")
print(f"Imágenes: {image_count}")

# Verificar si hay productos Monami
print("\n" + "=" * 60)
print("BÚSQUEDA VECTORIAL: Monami")
print("=" * 60)

# Búsqueda vectorial
results = db.vectorstore.similarity_search("Monami", k=10)
print(f"Encontrados: {len(results)}")

for i, doc in enumerate(results[:5], 1):
    meta = doc.metadata
    print(f"\n{i}. Tipo: {meta.get('type', 'N/A')}")
    print(f"   Filename: {meta.get('filename', 'N/A')}")
    print(f"   Product_name: {meta.get('product_name', 'N/A')}")
    print(f"   Product_names: {meta.get('product_names', 'N/A')}")
    print(f"   Content preview: {doc.page_content[:200]}...")

# Búsqueda específica en metadatos
print("\n" + "=" * 60)
print("BÚSQUEDA EN METADATOS: product_names contiene Monami")
print("=" * 60)

all_docs = col.get(limit=2000, include=["metadatas", "documents"])
monami_count = 0
examples = []
for i, meta in enumerate(all_docs['metadatas']):
    product_names = meta.get('product_names', '')
    product_name = meta.get('product_name', '')
    content = all_docs['documents'][i] if i < len(all_docs['documents']) else ''
    
    if 'Monami' in product_names or 'Monami' in product_name or 'monami' in content.lower():
        monami_count += 1
        if len(examples) < 3:
            examples.append({
                'type': meta.get('type', 'N/A'),
                'filename': meta.get('filename', 'N/A'),
                'product_name': product_name,
                'product_names': product_names,
                'date': meta.get('date', 'N/A')
            })

print(f"Total con 'Monami': {monami_count}")
for i, ex in enumerate(examples, 1):
    print(f"\n{i}. {ex}")
