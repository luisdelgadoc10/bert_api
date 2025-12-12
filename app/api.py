from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from app.model import cargar_modelo, predecir_texto
from dotenv import load_dotenv
import requests
import logging
import asyncio
import os
from typing import List, Dict

load_dotenv()

# Configurar logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

app = FastAPI(title="Detección de Extorsión")

# CORS para permitir peticiones desde Laravel
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ============================================================================
# VARIABLES GLOBALES
# ============================================================================
tokenizer = None
model = None
PALABRAS_CLAVE = []
LARAVEL_API_URL = os.getenv("LARAVEL_API_URL", "http://127.0.0.1:8000/api")

# Palabras clave por defecto (fallback)
PALABRAS_CLAVE_DEFAULT = [
    "bcp", "yape", "plin", "transferencia", "dinero", "plata",
    "urgente", "emergencia", "ayuda", "deposito", "cuenta",
    "saldo", "tarjeta", "prestamo", "deber", "banco", "pagar",
    "deuda", "cupo", "familia", "amenaza", "secuestro"
]

# ============================================================================
# EVENTOS DE INICIO Y CIERRE
# ============================================================================
@app.on_event("startup")
async def startup_event():
    """
    Se ejecuta al iniciar la aplicación.
    Carga el modelo BERT y las palabras clave desde Laravel.
    """
    global tokenizer, model, PALABRAS_CLAVE
    
    # 1. Cargar modelo BERT
    logger.info("🚀 Cargando modelo BERT...")
    try:
        tokenizer, model = cargar_modelo()
        logger.info("✅ Modelo BERT cargado exitosamente")
    except Exception as e:
        logger.error(f"❌ Error cargando modelo BERT: {e}")
        tokenizer, model = None, None
    
    # 2. Cargar palabras clave desde Laravel
    logger.info("🔄 Cargando palabras clave desde Laravel...")
    PALABRAS_CLAVE = await cargar_palabras_desde_laravel()
    # 🟢 Iniciar tarea en segundo plano cada 15 segundos
    asyncio.create_task(recargar_palabras_periodicamente(15))

@app.on_event("shutdown")
async def shutdown_event():
    """Se ejecuta al cerrar la aplicación."""
    logger.info("👋 Cerrando API de detección de extorsión...")

async def recargar_palabras_periodicamente(intervalo_segundos=15):
    """
    Tarea que se ejecuta en segundo plano para recargar palabras clave
    desde Laravel cada cierto tiempo.
    """
    global PALABRAS_CLAVE
    
    while True:
        try:
            nuevas_palabras = await cargar_palabras_desde_laravel()
            PALABRAS_CLAVE = nuevas_palabras
            logger.info(f"♻️ Palabras clave actualizadas automáticamente. Total: {len(PALABRAS_CLAVE)}")
        except Exception as e:
            logger.error(f"❌ Error recargando palabras automáticamente: {e}")
        
        await asyncio.sleep(intervalo_segundos)  # Esperar 15s

# ============================================================================
# FUNCIONES AUXILIARES
# ============================================================================
async def cargar_palabras_desde_laravel() -> List[str]:
    """
    Carga las palabras clave desde Laravel al iniciar.
    Si falla, usa palabras por defecto.
    
    Returns:
        Lista de palabras clave en minúsculas
    """
    try:
        url = f"{LARAVEL_API_URL}/palabras-clave"
        logger.info(f"📡 Consultando: {url}")
        
        response = requests.get(url, timeout=30)
        response.raise_for_status()
        
        data = response.json()
        
        # Extraer palabras del formato Laravel
        if isinstance(data, list):
            palabras = [item["palabra_clave"].lower() for item in data if "palabra_clave" in item]
        elif isinstance(data, dict) and "data" in data:
            palabras = [item["palabra_clave"].lower() for item in data["data"] if "palabra_clave" in item]
        else:
            logger.warning("⚠️ Formato de respuesta inesperado de Laravel")
            palabras = PALABRAS_CLAVE_DEFAULT
        
        logger.info(f"✅ {len(palabras)} palabras cargadas desde Laravel")
        return palabras if palabras else PALABRAS_CLAVE_DEFAULT
        
    except requests.Timeout:
        logger.error("⏱️ Timeout al conectar con Laravel (30s)")
        return PALABRAS_CLAVE_DEFAULT
        
    except requests.ConnectionError:
        logger.error("🔌 No se pudo conectar con Laravel. ¿Está corriendo en el puerto 8000?")
        return PALABRAS_CLAVE_DEFAULT
        
    except requests.RequestException as e:
        logger.error(f"❌ Error al obtener palabras de Laravel: {e}")
        return PALABRAS_CLAVE_DEFAULT
        
    except Exception as e:
        logger.error(f"❌ Error inesperado al cargar palabras: {e}")
        return PALABRAS_CLAVE_DEFAULT

def obtener_palabras_clave() -> List[str]:
    """
    Retorna las palabras clave cargadas en memoria.
    No hace ninguna petición HTTP.
    """
    return PALABRAS_CLAVE if PALABRAS_CLAVE else PALABRAS_CLAVE_DEFAULT

# ============================================================================
# MODELOS PYDANTIC
# ============================================================================
class Mensaje(BaseModel):
    texto: str
    
    class Config:
        json_schema_extra = {
            "example": {
                "texto": "Necesito que me hagas una transferencia urgente a mi cuenta BCP"
            }
        }

# ============================================================================
# ENDPOINTS
# ============================================================================
@app.get("/")
def home():
    """Endpoint raíz - información de la API"""
    return {
        "nombre": "API de Detección de Extorsión",
        "version": "2.0",
        "status": "online",
        "modelo_cargado": tokenizer is not None and model is not None,
        "palabras_en_memoria": len(PALABRAS_CLAVE),
        "endpoints": {
            "POST /detectar": "Analizar mensaje",
            "POST /recargar-palabras": "Recargar palabras desde Laravel",
            "GET /palabras": "Ver palabras en memoria",
            "GET /health": "Health check"
        }
    }

@app.get("/health")
def health():
    """Health check para monitoreo"""
    return {
        "status": "healthy",
        "modelo": "cargado" if model else "no_cargado",
        "palabras": len(PALABRAS_CLAVE)
    }

@app.get("/palabras")
def ver_palabras():
    """
    Endpoint para ver las palabras clave actualmente en memoria.
    Útil para debug.
    """
    return {
        "total": len(PALABRAS_CLAVE),
        "palabras": sorted(PALABRAS_CLAVE),
        "usando_default": PALABRAS_CLAVE == PALABRAS_CLAVE_DEFAULT
    }

@app.post("/recargar-palabras")
async def recargar_palabras():
    """
    Recarga las palabras clave desde Laravel sin reiniciar la API.
    Útil cuando se actualizan palabras en la base de datos.
    """
    global PALABRAS_CLAVE
    
    logger.info("🔄 Recargando palabras clave desde Laravel...")
    palabras_anteriores = len(PALABRAS_CLAVE)
    
    PALABRAS_CLAVE = await cargar_palabras_desde_laravel()
    palabras_nuevas = len(PALABRAS_CLAVE)
    
    return {
        "status": "ok",
        "mensaje": "Palabras recargadas exitosamente",
        "palabras_anteriores": palabras_anteriores,
        "palabras_nuevas": palabras_nuevas,
        "diferencia": palabras_nuevas - palabras_anteriores
    }

@app.post("/detectar")
def detectar_extorsion(mensaje: Mensaje):
    """
    Analiza un mensaje para detectar si es una extorsión.
    
    Args:
        mensaje: Objeto con el texto a analizar
        
    Returns:
        Dict con resultado del análisis
    """
    texto_preview = mensaje.texto[:100] + "..." if len(mensaje.texto) > 100 else mensaje.texto
    logger.info(f"📥 Analizando: {texto_preview}")
    
    # Validar que el modelo esté cargado
    if not tokenizer or not model:
        logger.error("❌ Modelo no está cargado")
        raise HTTPException(
            status_code=500, 
            detail="Modelo BERT no cargado. Reinicia la API."
        )
    
    # Validar que haya texto
    if not mensaje.texto or mensaje.texto.strip() == "":
        raise HTTPException(
            status_code=400,
            detail="El texto no puede estar vacío"
        )
    
    try:
        # Obtener palabras clave desde memoria (sin hacer request HTTP)
        palabras = obtener_palabras_clave()
        logger.info(f"🔑 Usando {len(palabras)} palabras clave")
        
        # Realizar predicción
        es_extorsion_modelo, palabras_detectadas = predecir_texto(
            mensaje.texto, 
            tokenizer, 
            model, 
            palabras
        )
        
        # IMPORTANTE: Solo es extorsión si hay palabras detectadas
        es_extorsion_final = bool(es_extorsion_modelo) and len(palabras_detectadas) > 0
        
        resultado = {
            "mensaje": mensaje.texto,
            "es_extorsion": es_extorsion_final,
            "palabras_detectadas": palabras_detectadas,
            "total_palabras_analizadas": len(palabras),
            "palabras_encontradas": len(palabras_detectadas)
        }
        
        emoji = "🚨" if es_extorsion_final else "✅"
        logger.info(f"{emoji} Resultado: es_extorsion={es_extorsion_final}, palabras={len(palabras_detectadas)}")
        
        return resultado
        
    except Exception as e:
        logger.error(f"❌ Error en análisis: {str(e)}", exc_info=True)
        raise HTTPException(
            status_code=500, 
            detail=f"Error al analizar mensaje: {str(e)}"
        )

# ============================================================================
# ENDPOINT DE ESTADÍSTICAS (OPCIONAL)
# ============================================================================
@app.get("/stats")
def obtener_estadisticas():
    """Estadísticas generales de la API"""
    return {
        "modelo": {
            "tipo": "BERT",
            "cargado": model is not None,
            "tokenizer_cargado": tokenizer is not None
        },
        "palabras_clave": {
            "total": len(PALABRAS_CLAVE),
            "usando_default": PALABRAS_CLAVE == PALABRAS_CLAVE_DEFAULT,
            "muestra": PALABRAS_CLAVE[:10] if PALABRAS_CLAVE else []
        },
        "configuracion": {
            "laravel_url": LARAVEL_API_URL,
            "palabras_default": len(PALABRAS_CLAVE_DEFAULT)
        }
    }