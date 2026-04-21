import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

RAIZ_PROYECTO = Path(__file__).resolve().parents[1]
if str(RAIZ_PROYECTO) not in sys.path:
    sys.path.insert(0, str(RAIZ_PROYECTO))

from fastapi_rag_api import Configuracion, crear_aplicacion, normalizar_metadatos, trocear_texto


@pytest.fixture()
def cliente(tmp_path: Path) -> TestClient:
    configuracion = Configuracion(
        directorio_chroma=tmp_path / "chroma",
        directorio_temporal=tmp_path / "temporales",
        tamano_chunk=120,
        solapamiento_chunk=20,
        top_k=4,
        modo_respuesta="local",
        modelo_openai="gpt-4o-mini",
        api_key_openai=None,
    )
    aplicacion = crear_aplicacion(configuracion)
    with TestClient(aplicacion) as test_client:
        yield test_client


def test_trocear_texto_genera_varios_fragmentos() -> None:
    texto = (
        "FastAPI es un framework moderno para construir APIs. "
        "Permite definir contratos claros con tipado. "
        "Tambien facilita pruebas y documentacion automatica. "
        "Se usa mucho en proyectos de datos e inteligencia artificial."
    )
    chunks = trocear_texto(texto, tamano_chunk=80, solapamiento_chunk=10)

    assert len(chunks) >= 2
    assert all(chunk.strip() for chunk in chunks)


def test_normalizar_metadatos_conserva_primitivos() -> None:
    metadatos = normalizar_metadatos(
        {
            "source": "archivo.txt",
            "pagina": 2,
            "activo": True,
            "detalle": ["a", "b"],
        }
    )

    assert metadatos["source"] == "archivo.txt"
    assert metadatos["pagina"] == 2
    assert metadatos["activo"] is True
    assert metadatos["detalle"] == "['a', 'b']"


def test_salud_y_crud_basico_de_colecciones(cliente: TestClient) -> None:
    respuesta_salud = cliente.get("/")
    assert respuesta_salud.status_code == 200
    assert respuesta_salud.json()["estado"] == "ok"

    respuesta_crear = cliente.post(
        "/collections",
        json={"nombre": "academica", "descripcion": "Coleccion de prueba"},
    )
    assert respuesta_crear.status_code == 201

    respuesta_listar = cliente.get("/collections")
    assert respuesta_listar.status_code == 200
    assert respuesta_listar.json()["colecciones"][0]["nombre"] == "academica"

    respuesta_eliminar = cliente.delete("/collections/academica")
    assert respuesta_eliminar.status_code == 200


def test_flujo_rag_consulta_y_estadisticas(cliente: TestClient) -> None:
    cliente.post("/collections", json={"nombre": "rag", "descripcion": "Prueba RAG"})
    respuesta_agregar = cliente.post(
        "/collections/rag/documents",
        json=[
            {
                "contenido": (
                    "La inteligencia artificial estudia sistemas capaces de aprender y resolver problemas. "
                    "Machine learning es una rama de la inteligencia artificial basada en datos."
                ),
                "metadatos": {"source": "ia.txt", "tema": "ia"},
            },
            {
                "contenido": (
                    "FastAPI es un framework de Python para crear APIs. "
                    "Su tipado facilita validaciones y documentacion automatica."
                ),
                "metadatos": {"source": "fastapi.txt", "tema": "backend"},
            },
        ],
    )
    assert respuesta_agregar.status_code == 201
    cuerpo_agregar = respuesta_agregar.json()
    assert cuerpo_agregar["total_documentos"] == 2
    assert cuerpo_agregar["total_chunks"] >= 2

    respuesta_consulta = cliente.post(
        "/collections/rag/query",
        json={"pregunta": "Que es machine learning?", "k": 3},
    )
    assert respuesta_consulta.status_code == 200
    cuerpo_consulta = respuesta_consulta.json()
    assert cuerpo_consulta["fuentes"]
    assert "machine learning" in cuerpo_consulta["respuesta"].lower()

    respuesta_stats = cliente.get("/collections/rag/stats")
    assert respuesta_stats.status_code == 200
    cuerpo_stats = respuesta_stats.json()
    assert cuerpo_stats["total_documentos"] == 2
    assert "ia.txt" in cuerpo_stats["fuentes"]


def test_chat_con_memoria_de_sesion(cliente: TestClient) -> None:
    cliente.post("/collections", json={"nombre": "chat", "descripcion": "Prueba chat"})
    cliente.post(
        "/collections/chat/documents",
        json=[
            {
                "contenido": (
                    "Scrum es un marco agil para organizar trabajo iterativo. "
                    "Kanban ayuda a visualizar el flujo de trabajo."
                ),
                "metadatos": {"source": "agilidad.txt"},
            }
        ],
    )

    primera = cliente.post(
        "/collections/chat/chat",
        json={"session_id": "sesion-1", "mensaje": "Que es Scrum?", "k": 2},
    )
    assert primera.status_code == 200
    assert len(primera.json()["historial"]) == 2

    segunda = cliente.post(
        "/collections/chat/chat",
        json={"session_id": "sesion-1", "mensaje": "Y que aporta Kanban?", "k": 2},
    )
    assert segunda.status_code == 200
    cuerpo = segunda.json()
    assert len(cuerpo["historial"]) == 4
    assert cuerpo["historial"][0]["rol"] == "usuario"


def test_upload_txt_y_eliminacion_por_documento(cliente: TestClient) -> None:
    cliente.post("/collections", json={"nombre": "archivos", "descripcion": "Carga"})

    respuesta_upload = cliente.post(
        "/collections/archivos/upload",
        files={
            "file": (
                "nota.txt",
                b"Python permite construir APIs y servicios de datos con relativa simplicidad.",
                "text/plain",
            )
        },
    )
    assert respuesta_upload.status_code == 201
    cuerpo_upload = respuesta_upload.json()
    documento_id = cuerpo_upload["documentos"][0]["id_documento"]

    respuesta_eliminar = cliente.delete(f"/collections/archivos/documents/{documento_id}")
    assert respuesta_eliminar.status_code == 200
    assert respuesta_eliminar.json()["chunks_eliminados"] >= 1

    respuesta_stats = cliente.get("/collections/archivos/stats")
    assert respuesta_stats.status_code == 200
    assert respuesta_stats.json()["total_documentos"] == 0


def test_upload_pdf_indexa_contenido(cliente: TestClient) -> None:
    cliente.post("/collections", json={"nombre": "pdfs", "descripcion": "Carga PDF"})
    ruta_pdf = RAIZ_PROYECTO / "docs" / "sample.pdf"

    with ruta_pdf.open("rb") as archivo_pdf:
        respuesta_upload = cliente.post(
            "/collections/pdfs/upload",
            files={"file": ("sample.pdf", archivo_pdf, "application/pdf")},
        )

    assert respuesta_upload.status_code == 201
    cuerpo_upload = respuesta_upload.json()
    assert cuerpo_upload["total_documentos"] == 1

    respuesta_consulta = cliente.post(
        "/collections/pdfs/query",
        json={"pregunta": "Que tipo de documento es?", "k": 2},
    )
    assert respuesta_consulta.status_code == 200
    assert "pdf" in respuesta_consulta.json()["respuesta"].lower()


def test_error_si_la_coleccion_no_existe(cliente: TestClient) -> None:
    respuesta = cliente.post(
        "/collections/inexistente/query",
        json={"pregunta": "Hola", "k": 2},
    )
    assert respuesta.status_code == 404
