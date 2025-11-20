"""Check if PEDIDO and CANCELADO PDFs are in the database."""

from src.database import VectorDatabase
from src.config import get_config

def check_status_documents():
    """Check documents by status in the database."""
    config = get_config()
    db = VectorDatabase()
    db.load_collection()

    # Get all documents from collection
    collection = db.client.get_collection(config.collection_name)
    results = collection.get(include=["documents", "metadatas"])

    # Count by status
    status_counts = {}
    status_files = {}

    for doc_text, meta in zip(results.get("documents", []) or [], results.get("metadatas", []) or []):
        status = (meta or {}).get("status", "")
        doc_type = (meta or {}).get("type", "")
        filename = (meta or {}).get("filename", "")

        # Only count PDF documents
        if doc_type == "pdf" or filename.endswith(".pdf"):
            if status:
                status_counts[status] = status_counts.get(status, 0) + 1

                # Track unique filenames
                if status not in status_files:
                    status_files[status] = set()
                if filename:
                    status_files[status].add(filename)

    print("\n=== Conteo de documentos PDF por estado ===\n")
    for status, count in sorted(status_counts.items()):
        unique_files = len(status_files.get(status, set()))
        print(f"{status}: {count} documentos ({unique_files} archivos unicos)")

    # Check specifically for PEDIDO and CANCELADO
    print("\n=== Detalle de PEDIDO ===")
    if "PEDIDO" in status_files:
        pedido_files = sorted(status_files["PEDIDO"])
        print(f"Total archivos PEDIDO: {len(pedido_files)}")
        for f in pedido_files[:10]:  # Show first 10
            print(f"  - {f}")
        if len(pedido_files) > 10:
            print(f"  ... y {len(pedido_files) - 10} mas")
    else:
        print("[ADVERTENCIA] No se encontraron documentos con estado PEDIDO")

    print("\n=== Detalle de CANCELADO ===")
    if "CANCELADO" in status_files:
        cancelado_files = sorted(status_files["CANCELADO"])
        print(f"Total archivos CANCELADO: {len(cancelado_files)}")
        for f in cancelado_files[:10]:  # Show first 10
            print(f"  - {f}")
        if len(cancelado_files) > 10:
            print(f"  ... y {len(cancelado_files) - 10} mas")
    else:
        print("[ADVERTENCIA] No se encontraron documentos con estado CANCELADO")

    # Summary - account for combined states
    print("\n=== Resumen ===")
    expected_pedido = 3
    expected_cancelado = 23

    # Count PEDIDO (including combined states)
    pedido_total = set()
    for status, files in status_files.items():
        if "PEDIDO" in status:
            pedido_total.update(files)

    # Count CANCELADO (including combined states and spelling variants)
    cancelado_total = set()
    for status, files in status_files.items():
        if "CANCELAD" in status:  # Catches CANCELADO, CANCELADA
            cancelado_total.update(files)

    actual_pedido = len(pedido_total)
    actual_cancelado = len(cancelado_total)

    print(f"PEDIDO (incluyendo estados combinados): {actual_pedido}/{expected_pedido} archivos")
    print(f"CANCELADO (incluyendo estados combinados): {actual_cancelado}/{expected_cancelado} archivos")

    if actual_pedido < expected_pedido or actual_cancelado < expected_cancelado:
        print("\n[ALERTA] Faltan archivos en la base de datos. Se recomienda re-ingestar.")
        print(f"  - Faltan {expected_pedido - actual_pedido} archivos PEDIDO")
        print(f"  - Faltan {expected_cancelado - actual_cancelado} archivos CANCELADO")
    else:
        print("\n[OK] Todos los archivos de PEDIDO y CANCELADO estan en la base de datos.")

if __name__ == "__main__":
    check_status_documents()
