from __future__ import annotations

import hashlib
import math
import os
import re
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

import chromadb
from dotenv import load_dotenv
from fastapi import Depends, FastAPI, File, HTTPException, Request, UploadFile, status
from pydantic import BaseModel, ConfigDict, Field
from pypdf import PdfReader

try:
    from openai import OpenAI
except ImportError:  # pragma: no cover
    OpenAI = None

load_dotenv()


def _ruta_proyecto() -> Path:
    return Path(__file__).resolve().parent


@dataclass(slots=True)
class Configuracion:
    directorio_chroma: Path
    directorio_temporal: Path
    tamano_chunk: int
    solapamiento_chunk: int
    top_k: int
    modo_respuesta: str
    modelo_openai: str
    api_key_openai: str | None

    @classmethod
    def desde_entorno(cls) -> "Configuracion":
        raiz = _ruta_proyecto()
        return cls(
            directorio_chroma=Path(os.getenv("DIRECTORIO_CHROMA", raiz / "chroma_db_api")),
            directorio_temporal=Path(os.getenv("DIRECTORIO_TEMPORAL", raiz / "temp_uploads")),
            tamano_chunk=int(os.getenv("TAMANO_CHUNK", "500")),
            solapamiento_chunk=int(os.getenv("SOLAPAMIENTO_CHUNK", "100")),
            top_k=int(os.getenv("TOP_K_RAG", "4")),
            modo_respuesta=os.getenv("MODO_RESPUESTA", "auto").lower(),
            modelo_openai=os.getenv("MODELO_OPENAI", "gpt-4o-mini"),
            api_key_openai=os.getenv("OPENAI_API_KEY"),
        )

    def preparar(self) -> None:
        self.directorio_chroma.mkdir(parents=True, exist_ok=True)
        self.directorio_temporal.mkdir(parents=True, exist_ok=True)


class ColeccionCrear(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "example": {
                "nombre": "animales",
                "descripcion": "Coleccion de documentos sobre animales",
            }
        },
    )

    nombre: str = Field(min_length=1, max_length=100)
    descripcion: str | None = Field(default=None, max_length=300)


class DocumentoEntrada(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "example": {
                "contenido": (
                    "El perro es un mamifero domestico. "
                    "Suele convivir con personas y puede cumplir tareas de compania y trabajo."
                ),
                "metadatos": {"source": "perros.txt", "tema": "animales"},
                "id_documento": "perros-001",
            }
        },
    )

    contenido: str = Field(min_length=1)
    metadatos: dict[str, Any] = Field(default_factory=dict)
    id_documento: str | None = Field(default=None, min_length=1, max_length=100)


class DocumentoProcesado(BaseModel):
    id_documento: str
    source: str
    chunks: int


class RespuestaAgregarDocumentos(BaseModel):
    mensaje: str
    total_documentos: int
    total_chunks: int
    documentos: list[DocumentoProcesado]


class ConsultaEntrada(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "example": {
                "pregunta": "Que informacion hay sobre perros?",
                "k": 3,
                "filtro": {"tema": "animales"},
            }
        },
    )

    pregunta: str = Field(min_length=1)
    k: int = Field(default=4, ge=1, le=20)
    filtro: dict[str, Any] | None = None


class FuenteRecuperada(BaseModel):
    id_chunk: str
    contenido: str
    metadatos: dict[str, Any]
    distancia: float | None = None


class RespuestaConsulta(BaseModel):
    respuesta: str
    fuentes: list[FuenteRecuperada]


class ChatEntrada(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "example": {
                "session_id": "sesion-demo",
                "mensaje": "Resumime lo que sabes sobre perros",
                "k": 3,
                "filtro": {"tema": "animales"},
            }
        },
    )

    session_id: str = Field(min_length=1, max_length=100)
    mensaje: str = Field(min_length=1)
    k: int = Field(default=4, ge=1, le=20)
    filtro: dict[str, Any] | None = None


class MensajeChat(BaseModel):
    rol: Literal["usuario", "asistente"]
    contenido: str


class RespuestaChat(BaseModel):
    session_id: str
    respuesta: str
    historial: list[MensajeChat]
    fuentes: list[FuenteRecuperada]


def trocear_texto(texto: str, tamano_chunk: int, solapamiento_chunk: int) -> list[str]:
    texto_limpio = re.sub(r"\s+", " ", texto).strip()
    if not texto_limpio:
        return []

    paso = max(tamano_chunk - solapamiento_chunk, 1)
    chunks: list[str] = []
    inicio = 0

    while inicio < len(texto_limpio):
        fin = min(inicio + tamano_chunk, len(texto_limpio))
        if fin < len(texto_limpio):
            corte = texto_limpio.rfind(" ", inicio, fin)
            if corte > inicio + paso // 2:
                fin = corte

        chunk = texto_limpio[inicio:fin].strip()
        if chunk and (not chunks or chunk != chunks[-1]):
            chunks.append(chunk)

        if fin >= len(texto_limpio):
            break

        inicio = max(fin - solapamiento_chunk, inicio + 1)

    return chunks


def normalizar_metadatos(metadatos: dict[str, Any]) -> dict[str, str | int | float | bool]:
    metadatos_normalizados: dict[str, str | int | float | bool] = {}
    for clave, valor in metadatos.items():
        if isinstance(valor, bool):
            metadatos_normalizados[clave] = valor
        elif isinstance(valor, (int, float, str)):
            metadatos_normalizados[clave] = valor
        elif valor is not None:
            metadatos_normalizados[clave] = str(valor)
    return metadatos_normalizados


class GeneradorEmbeddingsDeterministas:
    def __init__(self, dimension: int = 128) -> None:
        self.dimension = dimension

    def generar(self, texto: str) -> list[float]:
        vector = [0.0] * self.dimension
        for token in re.findall(r"\w+", texto.lower()):
            indice = int(hashlib.sha256(token.encode("utf-8")).hexdigest(), 16) % self.dimension
            vector[indice] += 1.0

        norma = math.sqrt(sum(valor * valor for valor in vector))
        if norma == 0.0:
            return vector
        return [valor / norma for valor in vector]

    def generar_lote(self, textos: list[str]) -> list[list[float]]:
        return [self.generar(texto) for texto in textos]


class GeneradorRespuestas:
    def __init__(self, configuracion: Configuracion) -> None:
        self.configuracion = configuracion
        self._cliente_openai = None
        if (
            configuracion.modo_respuesta in {"auto", "openai"}
            and configuracion.api_key_openai
            and OpenAI is not None
        ):
            self._cliente_openai = OpenAI(api_key=configuracion.api_key_openai)

    def responder(
        self,
        pregunta: str,
        contextos: list[str],
        historial: list[MensajeChat] | None = None,
    ) -> str:
        if not contextos:
            return "No encontre contexto suficiente en la coleccion para responder con sustento."

        if self._cliente_openai is not None:
            try:
                return self._responder_con_openai(pregunta, contextos, historial or [])
            except Exception:
                pass

        return self._responder_local(pregunta, contextos)

    def _responder_con_openai(
        self,
        pregunta: str,
        contextos: list[str],
        historial: list[MensajeChat],
    ) -> str:
        historial_texto = "\n".join(f"{mensaje.rol}: {mensaje.contenido}" for mensaje in historial[-6:])
        contexto = "\n\n".join(f"Fragmento {indice + 1}: {texto}" for indice, texto in enumerate(contextos))
        mensajes = [
            {
                "role": "system",
                "content": (
                    "Responde en castellano usando solo el contexto provisto. "
                    "Si el contexto no alcanza, dilo con claridad."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Historial reciente:\n{historial_texto or 'Sin historial previo.'}\n\n"
                    f"Contexto recuperado:\n{contexto}\n\n"
                    f"Pregunta: {pregunta}"
                ),
            },
        ]
        respuesta = self._cliente_openai.chat.completions.create(
            model=self.configuracion.modelo_openai,
            temperature=0,
            messages=mensajes,
        )
        contenido = respuesta.choices[0].message.content or ""
        return contenido.strip() or self._responder_local(pregunta, contextos)

    def _responder_local(self, pregunta: str, contextos: list[str]) -> str:
        palabras = {
            palabra
            for palabra in re.findall(r"\w+", pregunta.lower())
            if len(palabra) > 2
        }
        candidatos: list[tuple[int, str]] = []

        for contexto in contextos:
            for oracion in re.split(r"(?<=[.!?])\s+", contexto):
                oracion_limpia = oracion.strip()
                if not oracion_limpia:
                    continue
                puntaje = sum(1 for palabra in palabras if palabra in oracion_limpia.lower())
                candidatos.append((puntaje, oracion_limpia))

        candidatos.sort(key=lambda item: item[0], reverse=True)
        mejores = [texto for puntaje, texto in candidatos if puntaje > 0][:3]
        if not mejores:
            mejores = contextos[:2]

        respuesta = " ".join(mejores).strip()
        return respuesta or "No encontre contexto suficiente en la coleccion para responder con sustento."


class ServicioRAG:
    def __init__(self, configuracion: Configuracion) -> None:
        self.configuracion = configuracion
        self.configuracion.preparar()
        self.cliente = chromadb.PersistentClient(path=str(self.configuracion.directorio_chroma))
        self.embeddings = GeneradorEmbeddingsDeterministas()
        self.generador_respuestas = GeneradorRespuestas(configuracion)
        self.historiales: dict[str, list[MensajeChat]] = {}

    def crear_coleccion(self, nombre: str, descripcion: str | None) -> dict[str, Any]:
        try:
            self.cliente.create_collection(
                name=nombre,
                metadata={"descripcion": descripcion or ""},
            )
        except Exception as exc:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=f"No se pudo crear la coleccion '{nombre}': {exc}",
            ) from exc

        return {"mensaje": f"Coleccion '{nombre}' creada correctamente."}

    def listar_colecciones(self) -> dict[str, Any]:
        colecciones = self.cliente.list_collections()
        return {
            "colecciones": [
                {
                    "nombre": coleccion.name,
                    "descripcion": (coleccion.metadata or {}).get("descripcion", ""),
                    "total_chunks": coleccion.count(),
                }
                for coleccion in colecciones
            ]
        }

    def eliminar_coleccion(self, nombre: str) -> dict[str, Any]:
        try:
            self.cliente.delete_collection(name=nombre)
        except Exception as exc:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"La coleccion '{nombre}' no existe.",
            ) from exc

        prefijo = f"{nombre}::"
        for clave in list(self.historiales):
            if clave.startswith(prefijo):
                del self.historiales[clave]

        return {"mensaje": f"Coleccion '{nombre}' eliminada correctamente."}

    def agregar_documentos(
        self,
        nombre_coleccion: str,
        documentos: list[DocumentoEntrada],
    ) -> RespuestaAgregarDocumentos:
        coleccion = self._obtener_coleccion(nombre_coleccion)
        documentos_procesados: list[DocumentoProcesado] = []
        total_chunks = 0

        for documento in documentos:
            contenido = documento.contenido.strip()
            if not contenido:
                raise HTTPException(
                    status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                    detail="Todos los documentos deben tener contenido.",
                )

            documento_id = documento.id_documento or uuid4().hex
            chunks = trocear_texto(
                contenido,
                self.configuracion.tamano_chunk,
                self.configuracion.solapamiento_chunk,
            )
            if not chunks:
                raise HTTPException(
                    status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                    detail=f"No se pudieron generar chunks para el documento '{documento_id}'.",
                )

            metadatos_base = normalizar_metadatos(documento.metadatos)
            source = str(metadatos_base.get("source", f"{documento_id}.txt"))
            coleccion.delete(where={"documento_id": documento_id})

            ids: list[str] = []
            metadatos: list[dict[str, Any]] = []
            for indice, _ in enumerate(chunks):
                ids.append(f"{documento_id}:{indice}")
                metadatos.append(
                    {
                        **metadatos_base,
                        "documento_id": documento_id,
                        "source": source,
                        "indice_chunk": indice,
                        "total_chunks": len(chunks),
                    }
                )

            coleccion.add(
                ids=ids,
                documents=chunks,
                metadatas=metadatos,
                embeddings=self.embeddings.generar_lote(chunks),
            )

            documentos_procesados.append(
                DocumentoProcesado(
                    id_documento=documento_id,
                    source=source,
                    chunks=len(chunks),
                )
            )
            total_chunks += len(chunks)

        return RespuestaAgregarDocumentos(
            mensaje=f"Se agregaron {len(documentos_procesados)} documentos a '{nombre_coleccion}'.",
            total_documentos=len(documentos_procesados),
            total_chunks=total_chunks,
            documentos=documentos_procesados,
        )

    def eliminar_documento(self, nombre_coleccion: str, documento_id: str) -> dict[str, Any]:
        coleccion = self._obtener_coleccion(nombre_coleccion)
        resultado = coleccion.get(where={"documento_id": documento_id})
        ids = resultado.get("ids", [])
        if not ids:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"El documento '{documento_id}' no existe en '{nombre_coleccion}'.",
            )

        coleccion.delete(ids=ids)
        return {
            "mensaje": f"Documento '{documento_id}' eliminado correctamente.",
            "chunks_eliminados": len(ids),
        }

    def consultar(
        self,
        nombre_coleccion: str,
        pregunta: str,
        k: int,
        filtro: dict[str, Any] | None,
        historial: list[MensajeChat] | None = None,
    ) -> RespuestaConsulta:
        coleccion = self._obtener_coleccion(nombre_coleccion)
        resultado = coleccion.query(
            query_embeddings=[self.embeddings.generar(pregunta)],
            n_results=k,
            where=filtro or None,
            include=["documents", "metadatas", "distances"],
        )

        documentos = resultado.get("documents", [[]])[0]
        metadatos = resultado.get("metadatas", [[]])[0]
        distancias = resultado.get("distances", [[]])[0]

        fuentes = [
            FuenteRecuperada(
                id_chunk=metadato.get("documento_id", "") + f":{metadato.get('indice_chunk', 0)}",
                contenido=documento,
                metadatos=metadato,
                distancia=distancia,
            )
            for documento, metadato, distancia in zip(documentos, metadatos, distancias)
        ]

        respuesta = self.generador_respuestas.responder(
            pregunta=pregunta,
            contextos=documentos,
            historial=historial,
        )

        return RespuestaConsulta(respuesta=respuesta, fuentes=fuentes)

    def chatear(
        self,
        nombre_coleccion: str,
        session_id: str,
        mensaje: str,
        k: int,
        filtro: dict[str, Any] | None,
    ) -> RespuestaChat:
        clave = self._clave_historial(nombre_coleccion, session_id)
        historial = self.historiales.setdefault(clave, [])
        consulta = self.consultar(nombre_coleccion, mensaje, k, filtro, historial)
        historial.extend(
            [
                MensajeChat(rol="usuario", contenido=mensaje),
                MensajeChat(rol="asistente", contenido=consulta.respuesta),
            ]
        )
        return RespuestaChat(
            session_id=session_id,
            respuesta=consulta.respuesta,
            historial=historial,
            fuentes=consulta.fuentes,
        )

    def limpiar_chat(self, nombre_coleccion: str, session_id: str) -> dict[str, Any]:
        clave = self._clave_historial(nombre_coleccion, session_id)
        if clave in self.historiales:
            del self.historiales[clave]
        return {"mensaje": f"Sesion '{session_id}' limpiada correctamente."}

    def estadisticas(self, nombre_coleccion: str) -> dict[str, Any]:
        coleccion = self._obtener_coleccion(nombre_coleccion)
        resultado = coleccion.get(include=["metadatas"])
        metadatos = resultado.get("metadatas", [])
        fuentes = sorted({metadato.get("source", "sin_fuente") for metadato in metadatos})
        documentos = sorted({metadato.get("documento_id", "") for metadato in metadatos if metadato.get("documento_id")})
        return {
            "nombre": nombre_coleccion,
            "total_chunks": coleccion.count(),
            "total_documentos": len(documentos),
            "fuentes": fuentes,
        }

    def cargar_archivo(self, nombre_coleccion: str, nombre_archivo: str, contenido: bytes) -> RespuestaAgregarDocumentos:
        extension = Path(nombre_archivo).suffix.lower()
        if extension == ".txt":
            texto = self._leer_txt(contenido)
        elif extension == ".pdf":
            texto = self._leer_pdf(contenido)
        else:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Solo se admiten archivos .txt y .pdf.",
            )

        if not texto.strip():
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="El archivo no contiene texto legible.",
            )

        return self.agregar_documentos(
            nombre_coleccion,
            [
                DocumentoEntrada(
                    contenido=texto,
                    metadatos={"source": nombre_archivo, "tipo_archivo": extension.lstrip(".")},
                )
            ],
        )

    def _leer_txt(self, contenido: bytes) -> str:
        for codificacion in ("utf-8", "latin-1"):
            try:
                return contenido.decode(codificacion)
            except UnicodeDecodeError:
                continue
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="No se pudo decodificar el archivo de texto.",
        )

    def _leer_pdf(self, contenido: bytes) -> str:
        lector = PdfReader(BytesIO(contenido))
        paginas = [pagina.extract_text() or "" for pagina in lector.pages]
        return "\n".join(paginas).strip()

    def _obtener_coleccion(self, nombre: str):
        try:
            return self.cliente.get_collection(name=nombre)
        except Exception as exc:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"La coleccion '{nombre}' no existe.",
            ) from exc

    def _clave_historial(self, nombre_coleccion: str, session_id: str) -> str:
        return f"{nombre_coleccion}::{session_id}"


def obtener_servicio(request: Request) -> ServicioRAG:
    return request.app.state.servicio_rag


def crear_aplicacion(configuracion: Configuracion | None = None) -> FastAPI:
    configuracion = configuracion or Configuracion.desde_entorno()
    aplicacion = FastAPI(
        title="API RAG academica",
        version="2.0.0",
        description="API sencilla para colecciones, indexacion, recuperacion y chat con contexto.",
    )
    aplicacion.state.servicio_rag = ServicioRAG(configuracion)

    @aplicacion.get("/", tags=["Salud"])
    def salud(servicio: ServicioRAG = Depends(obtener_servicio)) -> dict[str, Any]:
        return {
            "estado": "ok",
            "servicio": "rag",
            "colecciones": len(servicio.cliente.list_collections()),
            "modo_respuesta": servicio.configuracion.modo_respuesta,
        }

    @aplicacion.post("/collections", status_code=status.HTTP_201_CREATED, tags=["Colecciones"])
    def crear_coleccion(
        coleccion: ColeccionCrear,
        servicio: ServicioRAG = Depends(obtener_servicio),
    ) -> dict[str, Any]:
        return servicio.crear_coleccion(coleccion.nombre, coleccion.descripcion)

    @aplicacion.get("/collections", tags=["Colecciones"])
    def listar_colecciones(servicio: ServicioRAG = Depends(obtener_servicio)) -> dict[str, Any]:
        return servicio.listar_colecciones()

    @aplicacion.delete("/collections/{nombre}", tags=["Colecciones"])
    def eliminar_coleccion(nombre: str, servicio: ServicioRAG = Depends(obtener_servicio)) -> dict[str, Any]:
        return servicio.eliminar_coleccion(nombre)

    @aplicacion.post(
        "/collections/{nombre}/documents",
        response_model=RespuestaAgregarDocumentos,
        status_code=status.HTTP_201_CREATED,
        tags=["Documentos"],
        summary="Agregar documentos",
        description="Recibe una lista de documentos de texto con metadatos opcionales y los indexa en la coleccion.",
    )
    def agregar_documentos(
        nombre: str,
        documentos: list[DocumentoEntrada],
        servicio: ServicioRAG = Depends(obtener_servicio),
    ) -> RespuestaAgregarDocumentos:
        return servicio.agregar_documentos(nombre, documentos)

    @aplicacion.delete("/collections/{nombre}/documents/{documento_id}", tags=["Documentos"])
    def eliminar_documento(
        nombre: str,
        documento_id: str,
        servicio: ServicioRAG = Depends(obtener_servicio),
    ) -> dict[str, Any]:
        return servicio.eliminar_documento(nombre, documento_id)

    @aplicacion.post(
        "/collections/{nombre}/query",
        response_model=RespuestaConsulta,
        tags=["Consulta"],
        summary="Consultar coleccion",
        description="Recupera contexto relevante desde la coleccion y genera una respuesta basada en los fragmentos encontrados.",
    )
    def consultar(
        nombre: str,
        consulta: ConsultaEntrada,
        servicio: ServicioRAG = Depends(obtener_servicio),
    ) -> RespuestaConsulta:
        return servicio.consultar(nombre, consulta.pregunta, consulta.k, consulta.filtro)

    @aplicacion.post(
        "/collections/{nombre}/chat",
        response_model=RespuestaChat,
        tags=["Chat"],
        summary="Chatear con una coleccion",
        description="Consulta la coleccion y mantiene historial por session_id para sostener una conversacion breve.",
    )
    def chatear(
        nombre: str,
        consulta: ChatEntrada,
        servicio: ServicioRAG = Depends(obtener_servicio),
    ) -> RespuestaChat:
        return servicio.chatear(nombre, consulta.session_id, consulta.mensaje, consulta.k, consulta.filtro)

    @aplicacion.delete("/collections/{nombre}/chat/{session_id}", tags=["Chat"])
    def limpiar_chat(
        nombre: str,
        session_id: str,
        servicio: ServicioRAG = Depends(obtener_servicio),
    ) -> dict[str, Any]:
        return servicio.limpiar_chat(nombre, session_id)

    @aplicacion.get("/collections/{nombre}/stats", tags=["Colecciones"])
    def estadisticas(nombre: str, servicio: ServicioRAG = Depends(obtener_servicio)) -> dict[str, Any]:
        return servicio.estadisticas(nombre)

    @aplicacion.post(
        "/collections/{nombre}/upload",
        response_model=RespuestaAgregarDocumentos,
        status_code=status.HTTP_201_CREATED,
        tags=["Documentos"],
        summary="Subir archivo",
        description="Acepta archivos .txt o .pdf, extrae el texto y lo indexa como un documento dentro de la coleccion.",
    )
    async def cargar_archivo(
        nombre: str,
        file: UploadFile = File(...),
        servicio: ServicioRAG = Depends(obtener_servicio),
    ) -> RespuestaAgregarDocumentos:
        contenido = await file.read()
        return servicio.cargar_archivo(nombre, file.filename or "archivo", contenido)

    return aplicacion


app = crear_aplicacion()
