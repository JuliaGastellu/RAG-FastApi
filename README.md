# Proyecto academico de RAG con FastAPI

Este repositorio contiene un mini proyecto academico para practicar conceptos de FastAPI, recuperacion de contexto y almacenamiento vectorial con ChromaDB. El objetivo no es construir una plataforma de produccion, sino una base clara, ejecutable y evaluable para trabajar un flujo RAG de punta a punta.

## Que resuelve

La API permite:

- crear, listar y eliminar colecciones
- agregar documentos de texto a una coleccion
- subir archivos `.txt` y `.pdf`
- fragmentar contenido en chunks
- indexar chunks en ChromaDB con embeddings deterministas locales
- consultar una coleccion con recuperacion de contexto
- mantener un chat con memoria por sesion
- obtener estadisticas simples de indexacion

## Flujo RAG implementado

El flujo funciona asi:

1. se recibe texto o un archivo
2. el contenido se fragmenta en chunks
3. cada chunk se transforma en un embedding determinista local
4. los chunks se guardan en ChromaDB junto con sus metadatos
5. una consulta genera su embedding
6. se recuperan los chunks mas cercanos
7. la respuesta se arma con el contexto recuperado

Por defecto la respuesta final se genera en modo local, sin depender de OpenAI. Si existe `OPENAI_API_KEY`, el sistema puede usar OpenAI como capa opcional de generacion, pero no es obligatorio para ejecutar ni testear el proyecto.

## Arquitectura

El proyecto mantiene una estructura deliberadamente simple:

- `fastapi_rag_api.py`: aplicacion FastAPI, modelos, servicio RAG y utilidades principales
- `tests/test_api.py`: pruebas unitarias e integracion del flujo critico
- `docs/`: documentos de ejemplo
- `requirements.txt`: dependencias necesarias para ejecutar y testear

## Variables de entorno

El proyecto soporta estas variables:

- `OPENAI_API_KEY`: habilita generacion con OpenAI de forma opcional
- `DIRECTORIO_CHROMA`: ruta del almacenamiento de ChromaDB
- `DIRECTORIO_TEMPORAL`: ruta de archivos temporales para uploads
- `TAMANO_CHUNK`: largo maximo de cada chunk
- `SOLAPAMIENTO_CHUNK`: solapamiento entre chunks
- `TOP_K_RAG`: cantidad de fragmentos a recuperar por defecto
- `MODO_RESPUESTA`: `local`, `openai` o `auto`
- `MODELO_OPENAI`: modelo a usar si OpenAI esta habilitado

Ejemplo de `.env`:

```env
OPENAI_API_KEY=tu_clave
MODO_RESPUESTA=auto
TAMANO_CHUNK=500
SOLAPAMIENTO_CHUNK=100
TOP_K_RAG=4
```

## Instalacion

En Windows:

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

En macOS o Linux:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Ejecucion

Levantar la API:

```bash
uvicorn fastapi_rag_api:app --reload
```

La aplicacion queda disponible en:

- `http://127.0.0.1:8000`
- `http://127.0.0.1:8000/docs`

## Pruebas

Ejecutar toda la suite:

```bash
pytest -q
```

La suite cubre:

- utilidades de chunking y normalizacion
- salud y CRUD de colecciones
- indexacion de documentos
- consulta RAG
- chat con memoria
- upload de archivos
- eliminacion de documentos
- manejo de errores por colecciones inexistentes

## Ejemplos de uso

En `http://127.0.0.1:8000/docs` ya quedan precargados ejemplos validos para los cuerpos JSON de los endpoints principales. Eso evita errores comunes de formato al probar desde Swagger.

Crear una coleccion:

```bash
curl -X POST http://127.0.0.1:8000/collections ^
  -H "Content-Type: application/json" ^
  -d "{\"nombre\":\"demo\",\"descripcion\":\"Coleccion academica\"}"
```

Agregar documentos:

```bash
curl -X POST http://127.0.0.1:8000/collections/demo/documents ^
  -H "Content-Type: application/json" ^
  -d "[{\"contenido\":\"FastAPI permite construir APIs modernas.\",\"metadatos\":{\"source\":\"fastapi.txt\"}}]"
```

Consultar:

```bash
curl -X POST http://127.0.0.1:8000/collections/demo/query ^
  -H "Content-Type: application/json" ^
  -d "{\"pregunta\":\"Que es FastAPI?\",\"k\":3}"
```

Chatear con memoria de sesion:

```bash
curl -X POST http://127.0.0.1:8000/collections/demo/chat ^
  -H "Content-Type: application/json" ^
  -d "{\"session_id\":\"sesion-1\",\"mensaje\":\"Resumime lo que dice la coleccion\",\"k\":3}"
```

Subir un archivo `.pdf` o `.txt`:

```bash
curl -X POST http://127.0.0.1:8000/collections/demo/upload ^
  -F "file=@docs/sample.pdf"
```

## Uso rapido desde /docs

Orden sugerido para probar la API desde Swagger:

1. ejecutar `POST /collections`
2. ejecutar `POST /collections/{nombre}/documents` o `POST /collections/{nombre}/upload`
3. ejecutar `POST /collections/{nombre}/query`
4. ejecutar `POST /collections/{nombre}/chat`
5. revisar `GET /collections/{nombre}/stats`

Si Swagger devuelve `422` con `json_invalid`, el problema suele estar en un JSON mal escrito, no en la logica de la API.

## Limitaciones reales

- La version actual prioriza robustez y testabilidad academica por encima de sofisticacion.
- El embedding por defecto es local y determinista, util para pruebas y evaluacion reproducible.
- La generacion con OpenAI es opcional y depende de credenciales validas.
- No hay autenticacion ni control de acceso, porque no forma parte del alcance academico.
