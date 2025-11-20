# Capalsa RAG – Envíos DHL + Productos Amazon (OCR)

Sistema RAG (Retrieval-Augmented Generation) para consultar y cruzar información de envíos DHL (PDFs) y productos disponibles en Amazon (capturas de pantalla), usando OCR, embeddings vectoriales y LLMs locales/cloud.

## Características

- 📄 OCR de PDFs (DHL) y 📷 OCR de imágenes (Amazon) con Tesseract
- 🔍 Extracción robusta de metadata: guía (AWB), producto, ASIN, fecha, estado, destinatario, dirección, ciudad/estado
- 💾 Base de datos vectorial persistente en ChromaDB (cosine) y embeddings via Ollama (`nomic-embed-text`)
- 🤖 LLM por defecto: `llama3.1:8b` (Ollama). También soporta mistral, qwen3, deepseek, gpt-oss y Gemini cloud
- 🎯 Búsqueda híbrida: exacta por número de guía + vectorial semántica
- 🟧🟦 Visualización en dos tablas: resultados del LLM (naranja) y documentos fuente (azul), con deduplicación
- 🧮 Filtro temporal (±N meses) para correlacionar productos y envíos

## Notas Operativas: Errores y Correcciones (para no empezar de cero)

Estas son las lecciones aprendidas y correcciones ya realizadas. Léelas antes de hacer cambios para no repetir trabajo.

## Referencia de Scripts (qué, por qué y cómo)

- `src/config.py`: Carga la configuración centralizada desde `config.yaml` y `.env`. Por qué: mantener parámetros (rutas, modelos, colección) en un solo lugar. Cómo: se usa internamente por los demás módulos.
- `src/metadata_extractor.py`: Extrae metadatos de nombre de archivo y contenido OCR del PDF. Por qué: normalizar guía, ASIN, fechas, estado, origen y destinatario. Cómo: se invoca desde `pdf_processor` durante la ingesta.
- `src/pdf_processor.py`: Ejecuta OCR (`spa+eng`), normaliza texto, combina metadatos y genera chunks. Por qué: convertir PDF a textos + metadatos listos para indexación. Cómo: se usa desde `ingest.py`.
- `src/embeddings.py`: Inicializa embeddings Ollama y crea vectores. Por qué: permitir búsquedas semánticas. Cómo: se usa desde `ingest.py`.
- `src/database.py`: Capa de acceso a ChromaDB (crear/obtener colección, upsert, búsqueda) y utilidades como `search_by_recipient`. Por qué: encapsular persistencia y consultas. Cómo: usado por ingesta y consultas.
- `src/ingest.py`: CLI de ingesta de PDFs. Por qué: construir/actualizar la base vectorial. Cómo:
  - `python -m src.ingest --source retrasados` (actualización incremental)
  - `python -m src.ingest --source retrasados --recreate` (reconstrucción completa solo si cambia el esquema)
- `src/query.py`: CLI de consultas RAG. Por qué: responder preguntas y mostrar fuentes. Cómo:
  - Interactivo: `python -m src.query`
  - Directo: `python -m src.query --query "¿Cuántos envíos?" --llm llama3.1:8b`
- `ingest_images.py`: Ingesta capturas de Amazon (`info-productos/`). Por qué: enriquecer el contexto con productos. Cómo: `python ingest_images.py`.
- `clean_old_images.py`: Limpia documentos de imágenes antiguos/inconsistentes. Por qué: evitar ruido. Cómo: `python clean_old_images.py`.
- `verify_recipients.py`: Verifica cobertura de destinatarios tras una ingesta. Por qué: asegurar que el extractor funciona y no regredimos. Cómo: `python verify_recipients.py`.

## Validaciones rápidas post-ingesta

```pwsh
# Cobertura de destinatarios y conteos básicos
python verify_recipients.py

# Contar documentos en la colección
python -c "import chromadb; c=chromadb.PersistentClient(path='data/chromadb'); print(c.get_collection('dhl_shipments').count())"
```
- Destinatario no detectado (root cause): El OCR sí contenía el nombre del cliente, pero el regex asumía un formato “TO: Nombre Contact” que no existe en los PDFs de DHL México. Resultado: solo 0.3% de envíos con destinatario. Corrección: `src/metadata_extractor.py` ahora detecta el nombre inmediatamente después de la línea “Mexico” (con o sin sufijo “Contact:”), admite 2–5 palabras y mayúsculas/minúsculas mixtas. Cobertura actual: ~65–78% en muestras aleatorias (el resto suelen ser variaciones/ruido de OCR). Recomendación: cuando se mejore el patrón, re-ingestar sin perder lo ya correcto (evitar `--recreate` salvo cambios de esquema).
- Origen vs destinatario: “CAPALSA” ya no se captura como destinatario. Se fija `origin="CAPALSA"` y si aparece “CAPALSA” en `recipient`, se limpia. Esto evita falsos positivos en búsquedas por cliente.
- Productos vs envíos en la búsqueda: Las imágenes de productos también se indexan. La consulta primero intenta: (1) guía exacta, (2) scan por nombre de destinatario, (3) vectorial semántica. Si tu consulta es por persona, el paso (2) recorre toda la colección y filtra por `recipient` (ver `VectorDatabase.search_by_recipient`).
- Control de versiones y datos sensibles: `.gitignore` incluye `retrasados/`, `info-productos/` y artefactos temporales/AI. No subas PDFs ni capturas con datos de clientes.

Resumen de proceso para cambios:
- Cambias extracción/regex → prueba con 10–20 PDFs → si mejora, ejecuta ingesta sin `--recreate` para no tirar la DB; usa `--recreate` solo si cambió el esquema o hay corrupción.
- Tras ingesta, valida cobertura de destinatarios con `verify_recipients.py` (ver sección “Validaciones”).

### Estrategia para no reiniciar el trabajo
- Evita `--recreate` por defecto; prefiera ingesta incremental.
- Documenta cada ajuste en esta sección con: problema → causa → corrección → cómo validar.
- Antes de cambiar regex, guarda ejemplos de PDFs que fallaron y que pasaron.
- Siempre corre `verify_recipients.py` al cerrar una sesión de cambios.

## Requisitos

### Software
- Python 3.13 (recomendado; 3.11+ debería funcionar)
- [Ollama](https://ollama.ai) (para modelos locales)
- [Tesseract OCR](https://github.com/tesseract-ocr/tesseract) instalado en `C:\Program Files\Tesseract-OCR\`

### Dependencias Python
```pwsh
pip install -r requirements.txt
```

## Instalación

### 1. Instalar Tesseract OCR
```bash
winget install UB-Mannheim.TesseractOCR
```

### 2. Instalar modelos Ollama
```pwsh
ollama pull nomic-embed-text
ollama pull llama3.1:8b
# Opcionales
ollama pull mistral:7b
ollama pull qwen3:4b
ollama pull qwen3:8b
ollama pull deepseek-r1:8b
ollama pull gpt-oss:20b
```

### 3. Configurar API de Gemini (opcional)
Si quieres usar Gemini API, crea un archivo `.env`:
```pwsh
GEMINI_API_KEY=tu_api_key_aqui
OLLAMA_BASE_URL=http://localhost:11434
LOG_LEVEL=INFO
```

## Uso

### Paso 1: Ingesta de PDFs (DHL)

Procesa todos los PDFs y crea la base de datos vectorial:

```pwsh
python -m src.ingest --source retrasados --recreate
```

**Opciones:**
- `--source`: Carpeta con PDFs (default: `retrasados`)
- `--recreate`: Borra la base de datos existente y crea una nueva
- `--batch-size`: Tamaño de lote para procesamiento (default: 10)
- `--log-level`: Nivel de logging (DEBUG, INFO, WARNING, ERROR)

**Proceso:**
1. Escanea PDFs recursivamente en subcarpetas
2. Extrae texto con OCR (Tesseract)
3. Extrae metadata de nombres de archivo y contenido
4. Crea embeddings con Ollama (nomic-embed-text)
5. Almacena en ChromaDB

**Tiempo estimado:** ~2 segundos por PDF

### Paso 1.5: Ingesta de Imágenes (Amazon)

Procesa capturas en `info-productos/` y crea documentos con `type=product_image` y `products_text`.

```pwsh
# Limpia imágenes antiguas que no tengan products_text consistente
python clean_old_images.py

# Ingesta de todas las capturas
python ingest_images.py
```

### Paso 2: Consultas

#### Modo Interactivo (Recomendado)

```pwsh
python -m src.query
```

**Características del modo interactivo:**
1. **Escribe tu pregunta** en español
2. **Selecciona el LLM** para responder:
   ```
   Selecciona el LLM para responder:
     1. llama3.2 (actual)
     2. mistral
     3. qwen2.5
     4. gemma2
     5. deepseek-r1:1.5b
     6. gemini

   Con cual respondo? (1-6, Enter=usar actual):
   ```
3. **Obtén la respuesta** con fuentes
4. **Repite** para hacer más preguntas
5. **Sal** escribiendo `salir` o presionando `Ctrl+C`

**Ejemplo de sesión (recortado):**
```
============================================================
Capalsa RAG - Modo Consulta Interactivo
============================================================

[*] Loading vector database...
[OK] Loaded 997 documents from ChromaDB

[*] Initializing LLM: llama3.1:8b
[OK] LLM ready

Sistema listo!
Comandos: 'salir' o Ctrl+C para terminar

------------------------------------------------------------
Pregunta: ¿Qué productos tengo retrasados?

Selecciona el LLM para responder:
  1. llama3.1:8b (actual)
  2. mistral:7b
  3. qwen3:4b
  4. qwen3:8b
  5. gemini

Con cual respondo? (1-5, Enter=usar actual): 1

[*] Switching to llama3.1:8b...
[OK] Switched to llama3.1:8b

[*] Searching for relevant information...

============================================================
Respuesta del LLM (resumen):
============================================================
Tienes productos retrasados y 2 guías en estado Done:

1. FarnamWonder (ASIN: B000QFQ90E)
   - Guía: 6417933082
   - Fecha: 2025-05-11

2. OvernightStainRemover (ASIN: B0BQ4X6JBH)
   - Guía: 5341980523
   - Fecha: 2025-05-11

3. ZeolitePolvo (ASIN: B07WPF4KDX)
   - Guía: 6416803702
   - Fecha: 2025-05-11
============================================================

[*] Fuentes (3 documentos):
------------------------------------------------------------

[1] RETRASADO-0511-FarnamWonder-B000QFQ90E-Dhl.pdf
    Producto: FarnamWonder
    ASIN: B000QFQ90E
    Estado: RETRASADO
    Guía: 6417933082
    Fecha: 2025-05-11

[2] RETRASADO-0511-OvernightStainRemover-B0BQ4X6JBH-Dhl.pdf
    Producto: OvernightStainRemover
    ASIN: B0BQ4X6JBH
    Estado: RETRASADO
    Guía: 5341980523
    Fecha: 2025-05-11

[3] RETRASADO-0511-ZeolitePolvo-B07WPF4KDX-Dhl.pdf
    Producto: ZeolitePolvo
    ASIN: B07WPF4KDX
    Estado: RETRASADO
    Guía: 6416803702
    Fecha: 2025-05-11

------------------------------------------------------------
Pregunta: ¿Cuántos envíos tengo en total?

Selecciona el LLM para responder:
  1. llama3.2
  2. mistral
  3. qwen2.5 (actual)
  4. gemma2
  5. deepseek-r1:1.5b
  6. gemini

Con cual respondo? (1-6, Enter=usar actual): 6

[*] Switching to gemini...
[OK] Switched to gemini

[*] Searching for relevant information...

============================================================
Respuesta:
============================================================
Basándome en los documentos disponibles, tienes un total de 663 envíos
procesados en el sistema.
============================================================

------------------------------------------------------------
Pregunta: salir

Hasta luego!
```

#### Modo Consulta Directa

Para una sola pregunta desde la línea de comandos:

```pwsh
python -m src.query --query "¿Cuántos envíos tengo?" --llm gemini
```

**Opciones:**
- `--query`: Tu pregunta
- `--llm`: LLM a usar (llama3.1:8b, mistral:7b, qwen3:4b, qwen3:8b, gemini)
- `--no-sources`: No mostrar documentos fuente
- `--search-only`: Solo buscar, no generar respuesta con LLM

#### Uso programático (con filtro por fecha ±N meses)

```python
from src.query import RAGQueryEngine

q = RAGQueryEngine()  # usa el LLM por defecto del config
answer = q.query(
  "Productos Monami y sus envíos relacionados",
  show_sources=True,
  filter_date="2025-09-15",   # YYYY-MM-DD
  date_range_months=2
)
print(answer)
```

## Ejemplos de Consultas

### Búsquedas por Producto
```
¿Qué envíos tengo del producto Monami?
Busca todos los productos LoctiteNaval
Muéstrame información sobre FarnamWonder
```

### Búsquedas por Estado
```
¿Cuáles productos están retrasados?
Muéstrame los envíos cancelados
¿Cuántos pedidos tengo en estado Done?
Lista todos los pedidos pendientes
```

### Búsquedas por Fecha
```
Envíos del 15 de octubre
¿Qué pedidos hice en septiembre?
Muéstrame los envíos de noviembre 2024
```

### Búsquedas por ASIN
```
Dame información del ASIN B000C014ZI
¿Qué producto tiene el ASIN B00NRRSA5U?
Busca el ASIN B07BXLKZMR
```

### Búsquedas por Número de Guía
```
¿Cuál es el estado del envío con guía 6417933082?
Busca la guía 5341980523
Dame detalles del tracking 6416803702
```

### Consultas Generales
```
¿Cuántos envíos tengo en total?
¿Cuál es el producto más común?
Dame un resumen de mis pedidos retrasados
¿Qué envíos están pendientes de entrega?
```

## Estructura de Archivos PDF

El sistema extrae metadata de nombres de archivo con los siguientes formatos:

### Formatos Soportados

1. **Con dos fechas:**
   ```
   [STATUS]-DDMM-DDMMYY-PRODUCT-[ASIN]-Dhl.pdf
   Ejemplo: PEDIDO-1510-151024-LoctiteNaval-B000C014ZI-Dhl.pdf
   ```

2. **Con dos fechas DDMM:**
   ```
   DDMM-DDMM-PRODUCT-[ASIN]-Dhl.pdf
   Ejemplo: 0411-0110-Monami24pack-B08CNJCP6Y-Dhl.pdf
   ```

3. **Con fecha completa DDMMYY:**
   ```
   DDMMYY-PRODUCT-[ASIN]-Dhl.pdf
   Ejemplo: 040425-AppleBrand-B002626OLY-Dhl.pdf
   ```

4. **Con una fecha:**
   ```
   [STATUS]-DDMM-PRODUCT-[ASIN]-Dhl.pdf
   Ejemplo: RETRASADO-1311-Monami12pack-B00NRRSA5U-Dhl.pdf
   ```

### Estados Soportados
- `PEDIDO` - En proceso de pedido
- `RETRASADO` - Envío retrasado
- `CANCELADO` - Pedido cancelado
- `Done` - Entregado (inferido de carpeta)
- Estados compuestos: `PEDIDO-RETRASADO`, `CANCELADO-RETRASADO`, etc.

### ASIN (opcional)
- Formato: `B[0-9A-Z]{9}` (código Amazon)
- Ejemplo: `B000C014ZI`
- Si no está presente en el nombre de archivo, se marca como "Not found"

## Configuración

### config.yaml

```yaml
# Directorios
directories:
  pdf_source: "retrasados"
  chroma_db: "data/chromadb"

# Ollama (modelos locales)
ollama:
  base_url: "http://localhost:11434"
  embedding_model: "nomic-embed-text"
  default_llm: "llama3.1:8b"
  llm_models:
    - "llama3.1:8b"
    - "mistral:7b"
    - "qwen3:4b"
    - "qwen3:8b"
    - "deepseek-r1:8b"
    - "gpt-oss:20b"

# Gemini (cloud)
gemini:
  model: "gemini-2.5-flash"
  temperature: 0.7

# ChromaDB
chromadb:
  collection_name: "dhl_shipments"
  distance_metric: "cosine"

# Procesamiento PDF
pdf_processing:
  chunk_size: 1000
  chunk_overlap: 200

# Consultas
query:
  top_k: 5  # Número de chunks a recuperar
  temperature: 0.7
  max_tokens: 2000
```

### Variables de Entorno (.env)

```bash
GEMINI_API_KEY=tu_api_key_aqui
OLLAMA_BASE_URL=http://localhost:11434
LOG_LEVEL=INFO
```

## Arquitectura

```
      ┌──────────────┐
      │ info-productos│ (capturas Amazon)
      └─────┬────────┘
       │
       ▼
     ┌───────────────┐
     │ OCR Imágenes  │  (pytesseract)
     └─────┬─────────┘
      │ products_text + metadata (type=product_image)
      ▼
┌─────────────┐   ┌──────────────────────────┐
│  PDFs DHL   │   │ OCR PDFs + extractor     │
└─────┬───────┘   │ (header TRACKING/ASIN)   │
      │           └──────────┬───────────────┘
      ▼                      ▼
┌──────────────────────┐  ┌──────────────────────┐
│  Text Splitter       │  │  Text Splitter       │
└────────┬─────────────┘  └────────┬─────────────┘
    └───────────────┬──────────┘
          ▼
      ┌──────────────────────┐
      │ Embeddings (Ollama)  │  nomic-embed-text
      └──────────┬───────────┘
            ▼
      ┌──────────────────────┐
      │  ChromaDB Persistente│
      └──────────┬───────────┘
            ▼
      ┌──────────────────────┐
      │ RAGQueryEngine (LLM) │  llama3.1:8b / Gemini
      └──────────┬───────────┘
            ▼
      ┌──────────────────────┐
      │ Respuesta + Tablas   │  Naranja (LLM) / Azul (fuentes)
      └──────────────────────┘

    ## Cómo Funciona (flujo resumido)

    - Ingesta: Recorre `retrasados/` y extrae texto con OCR (Tesseract). Se combinan metadatos del nombre del archivo y del contenido OCR.
    - Extracción de metadatos: `src/metadata_extractor.py` resuelve guía, producto, ASIN, estado, fecha, origen y destinatario. Para destinatario, usa el patrón real de los PDFs DHL MX (nombre debajo de “Mexico”).
    - Chunking y embeddings: `src/pdf_processor.py` crea chunks y `src/embeddings.py` genera embeddings con Ollama `nomic-embed-text`.
    - Persistencia: `src/database.py` guarda todo en ChromaDB (persistente en `data/chromadb`).
    - Consulta: `src/query.py` resuelve preguntas con prioridad: (1) coincidencia exacta de guía; (2) scan de destinatario; (3) búsqueda vectorial y respuesta con LLM.
```

## Comparación de LLMs

### Modelos Locales (Ollama)

| Modelo        | Tamaño aprox | Velocidad | Precisión | Uso Recomendado |
|---------------|--------------|-----------|-----------|-----------------|
| llama3.1:8b   | ~4.7GB       | Rápido    | Alta      | General, estable |
| mistral:7b    | ~4GB         | Medio     | Alta      | Respuestas detalladas |
| qwen3:4b      | ~2.5GB       | Rápido    | Alta      | Ligero, español |
| qwen3:8b      | ~4.5GB       | Medio     | Alta      | General, buen balance |
| deepseek-r1:8b| ~4.5GB       | Medio     | Media     | Razonamiento rápido |

### Modelo Cloud

| Modelo | Costo | Velocidad | Precisión | Uso Recomendado |
|--------|-------|-----------|-----------|-----------------|
| gemini-2.5-flash | Bajo | Muy rápido | Muy alta | Producción, consultas complejas |

**Recomendación:**
- Diario: `llama3.1:8b` o `qwen3:8b`
- Análisis detallado: `mistral:7b` o `gemini-2.5-flash`
- Liviano: `qwen3:4b`

## Solución de Problemas

### Error: "No module named 'langchain.docstore'"
```bash
pip install --upgrade langchain langchain-core langchain-community
```

### Error: Tesseract no encontrado
```bash
# Instalar Tesseract
winget install UB-Mannheim.TesseractOCR

# O descargar de: https://github.com/tesseract-ocr/tesseract
```

### Error: Ollama no responde
```bash
# Verificar que Ollama está corriendo
ollama list

# Iniciar servicio Ollama si no está activo
ollama serve
```

### PDFs sin texto extraído
- Los PDFs se procesan con OCR automáticamente
- Asegúrate de que Tesseract está instalado correctamente
- Revisa los logs para ver errores específicos

### Base de datos vacía
```pwsh
# Re-ingestar PDFs
python -m src.ingest --source retrasados --recreate
```

### Error: LLM no disponible o 404 (modelo no encontrado)
```pwsh
# Descargar el modelo faltante
ollama pull llama3.1:8b

# Verificar modelos instalados
ollama list
```

### `products_text` aparece como N/A en productos
- Ejecuta `python clean_old_images.py` y luego `python ingest_images.py`
- Verifica que las imágenes estén en `info-productos/`

## Comandos Útiles

```pwsh
# Ver estadísticas de la base de datos
python -c "import chromadb; client = chromadb.PersistentClient(path='data/chromadb'); print('Total documentos:', client.get_collection('dhl_shipments').count())"

# Limpiar base de datos (¡borra todo!)
Remove-Item -Recurse -Force data/chromadb

# Re-ingestar desde cero
python -m src.ingest --source retrasados --recreate

# Consulta con logging detallado
python -m src.query --log-level DEBUG --query "test"

# Búsqueda sin LLM (solo vectores)
python -m src.query --query "Monami" --search-only

# Probar varios LLMs con la misma pregunta (PowerShell)
$llms = @('llama3.1:8b','mistral:7b','qwen3:4b','qwen3:8b')
foreach ($llm in $llms) {
  Write-Host "=== Testing $llm ==="
  python -m src.query --llm $llm --query "¿Qué productos están retrasados?" --no-sources
}
```

## Estructura del Proyecto

```
capalsa-rag/
├── src/                      # Código fuente
│   ├── config.py            # Gestión de configuración
│   ├── metadata_extractor.py  # Extracción de metadata de PDFs
│   ├── pdf_processor.py     # Procesamiento OCR de PDFs
│   ├── embeddings.py        # Generación de embeddings
│   ├── database.py          # Operaciones con ChromaDB
│   ├── ingest.py            # Script de ingesta
│   └── query.py             # Sistema de consultas interactivo
├── data/
│   └── chromadb/            # Base de datos vectorial
├── retrasados/              # Carpeta con PDFs DHL
│   ├── PEDIDO/
│   ├── RETRASADO/
│   ├── CANCELADO/
│   └── Done/
├── info-productos/          # Capturas de Amazon (ingesta imágenes)
├── config.yaml              # Configuración principal
├── requirements.txt         # Dependencias Python
├── .env.example            # Ejemplo de variables de entorno
├── CLAUDE.md               # Documentación para desarrollo
├── ingest_images.py         # Ingesta de imágenes Amazon
├── clean_old_images.py      # Limpia docs de imágenes antiguos
└── README.md               # Este archivo
```

## Mejores Prácticas

1. **Organiza tus PDFs** en carpetas por estado (PEDIDO, RETRASADO, CANCELADO, Done)
2. **Usa nombres consistentes** siguiendo los formatos soportados
3. **Re-ingesta periódicamente** cuando agregues nuevos PDFs
4. **Prueba con diferentes LLMs** para encontrar el que mejor funciona para tu caso
5. **Usa modo interactivo** para sesiones de trabajo largas
6. **Usa consultas directas** para automatización o scripts

## Créditos

- **OCR**: Tesseract
- **Embeddings**: Ollama (nomic-embed-text)
- **LLMs**: Ollama (llama3.1:8b, mistral:7b, qwen3:4b/8b, deepseek-r1:8b, gpt-oss:20b), Google Gemini
- **Vector DB**: ChromaDB
- **Framework**: LangChain

## Guion para TikTok (mini-episodios 30–60s)

1) Visión General
- Hook: “Unifiqué envíos DHL y productos Amazon con IA”
- Qué es RAG y datasets (PDFs + screenshots)
- Demo rápida: `python -m src.query` mostrando tablas naranja/azul

2) Ingesta y OCR
- `python -m src.ingest` para PDFs y `python ingest_images.py` para imágenes
- Explica encabezado enriquecido (TRACKING/ASIN/FECHA) y `products_text`
- Resultado: “997 documentos en Chroma”

3) Extracción Inteligente
- Regex AWB a prueba de OCR (O→0, I/l/|→1, S→5…)
- `products_text` con precio/entrega/vendedor
- Chroma sin listas: serializamos a string

4) Consultas y Visualización
- Búsqueda exacta de guías y luego vectorial
- Tablas: naranja (LLM) y azul (fuentes), deduplicación
- Origen “CAPALSA” y estados coloreados

5) Filtro por Fecha y Modelos
- Uso programático con `filter_date="YYYY-MM-DD"` ±2 meses
- Cambiar de LLM (Ollama/Gemini) según caso
- CTA: “¿Quieres el repo y comandos? Están en el README”

## Licencia

Proyecto interno Capalsa
