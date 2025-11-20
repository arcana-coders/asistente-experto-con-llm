"""
Verifica cuántos destinatarios se capturaron después de la re-ingesta.
"""
from src.database import VectorDatabase

print("Conectando a la base de datos...")
db = VectorDatabase()
db.load_collection()

print("Obteniendo todos los documentos...")
coll = db.client.get_collection('dhl_shipments')
res = coll.get(include=['metadatas'])

# Count recipients
all_metadatas = res.get('metadatas', [])
total_docs = len(all_metadatas)
shipments = [m for m in all_metadatas if 'tracking_number' in m]
products = [m for m in all_metadatas if 'asin' in m and 'tracking_number' not in m]

recipients = [m.get('recipient', '') for m in shipments if m.get('recipient') and m.get('recipient') not in ['', 'CAPALSA']]
unique_recipients = sorted(set(recipients))

print(f"\n{'='*60}")
print(f"RESULTADOS DE LA BASE DE DATOS")
print(f"{'='*60}")
print(f"Total documentos: {total_docs}")
print(f"  - Envíos (shipments): {len(shipments)}")
print(f"  - Productos (products): {len(products)}")
print(f"\nDestinatarios capturados: {len(recipients)}/{len(shipments)} ({100*len(recipients)/len(shipments):.1f}%)")
print(f"Destinatarios únicos: {len(unique_recipients)}")

if len(unique_recipients) <= 30:
    print(f"\nTodos los destinatarios:")
    for i, r in enumerate(unique_recipients, 1):
        print(f"  {i:3}. {r}")
else:
    print(f"\nPrimeros 30 destinatarios:")
    for i, r in enumerate(unique_recipients[:30], 1):
        print(f"  {i:3}. {r}")
    print(f"  ... y {len(unique_recipients)-30} más")

print(f"\n{'='*60}")
