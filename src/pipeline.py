"""
pipeline.py — Pipeline operativo de inferencia para detección de residuos
==========================================================================

Visión Inteligente · Maestría en IA · Unidad 4 · Actividad 4.1

¿Qué es esto?
-------------
El modelo entrenado en la Actividad 3.3 (YOLO11n, archivo ``.pt``) es el
*motor*. Este módulo es el *chasis*: todo lo que hace falta alrededor del
motor para usarlo con imágenes nuevas, sin intervención manual y siempre de
la misma forma.

El recorrido de una imagen por el pipeline es:

    ┌─────────┐   ┌───────────┐   ┌────────────────┐   ┌───────────┐   ┌────────────────┐   ┌────────┐
    │ ENTRADA │ → │ VALIDACIÓN│ → │ PREPROCESAMIENTO│ → │ INFERENCIA│ → │ POSPROCESAMIENTO│ → │ SALIDA │
    └─────────┘   └───────────┘   └────────────────┘   └───────────┘   └────────────────┘   └────────┘
      archivo,      ¿existe?       letterbox 416 px       red YOLO11n     umbral, NMS,          JSON, CSV,
      carpeta       ¿se lee?       BGR→RGB, /255          (2.6 M parám.)  regreso a pixeles     imagen con
      o video       ¿tamaño?       HWC→CHW, lote                          originales            cajas, log

Decisión de diseño importante
-----------------------------
Ultralytics ya trae todo esto dentro de ``modelo.predict()``. Aquí lo
implementamos **a mano**, paso por paso, por dos razones:

1. Didáctica: cada etapa queda visible, se puede inspeccionar y medir por
   separado (la actividad pide implementar el pre y el posprocesamiento).
2. Operativa: en producción conviene saber exactamente qué le pasa a cada
   imagen. Si mañana el modelo se exporta a ONNX o a un dispositivo edge,
   ``predict()`` ya no existe, pero estas funciones sí se pueden reutilizar.

Para no inventar nada, cada paso replica lo que hace Ultralytics al
entrenar y predecir (mismo letterbox, mismo valor de relleno, misma NMS).
El notebook de la actividad comprueba que ambos caminos dan el mismo
resultado.

Uso mínimo
----------
>>> from src.pipeline import PipelineResiduos
>>> pipe = PipelineResiduos('config/config.yaml')
>>> resultado = pipe.predecir('data/ejemplos/lata.jpg')
>>> resultado.detecciones[0].nombre, resultado.detecciones[0].confianza
('metal', 0.91)
"""

from __future__ import annotations

import csv
import json
import logging
import os
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable, Iterator

import cv2
import numpy as np
import torch
import torchvision
import yaml


# =============================================================================
# 1. ESTRUCTURAS DE DATOS DE SALIDA
# =============================================================================
# Usamos dataclasses en lugar de diccionarios sueltos para que la salida del
# pipeline tenga siempre la misma forma: cualquier programa que la consuma
# (una API, una base de datos, un tablero) sabe qué campos esperar.

@dataclass
class Deteccion:
    """Un objeto encontrado en la imagen.

    Atributos
    ---------
    clase_id : int
        Índice de la clase en el modelo (0 = cartón, 1 = metal, 2 = plástico).
    clase : str
        Nombre interno de la clase, tal como se entrenó (``cardboard``...).
    nombre : str
        Nombre en español para mostrar al usuario.
    confianza : float
        Probabilidad que el modelo asigna a esa clase (0 a 1).
    caja : list[float]
        Coordenadas ``[x1, y1, x2, y2]`` en píxeles de la imagen ORIGINAL
        (esquina superior izquierda y esquina inferior derecha).
    """
    clase_id: int
    clase: str
    nombre: str
    confianza: float
    caja: list[float]


@dataclass
class Resultado:
    """Todo lo que el pipeline sabe de una imagen procesada.

    Además de las detecciones, guarda el tiempo de cada etapa. Medir por
    etapa es lo que permite saber DÓNDE está el cuello de botella antes
    de intentar optimizar.
    """
    fuente: str
    ancho: int
    alto: int
    detecciones: list[Deteccion] = field(default_factory=list)
    tiempos_ms: dict[str, float] = field(default_factory=dict)
    error: str | None = None

    @property
    def latencia_total_ms(self) -> float:
        """Suma de las etapas: lo que tarda la imagen de punta a punta."""
        return sum(self.tiempos_ms.values())

    def a_dict(self) -> dict:
        """Versión serializable a JSON."""
        d = asdict(self)
        d["latencia_total_ms"] = round(self.latencia_total_ms, 2)
        return d


# =============================================================================
# 2. FUNCIONES DE PREPROCESAMIENTO
# =============================================================================
# Son funciones "puras": reciben datos y devuelven datos, sin depender del
# modelo. Así se pueden probar y visualizar por separado en el notebook.

def letterbox(imagen: np.ndarray, tam: int, stride: int = 32,
              rectangular: bool = True, relleno: int = 114) -> tuple[np.ndarray, dict]:
    """Redimensiona la imagen a ``tam`` píxeles SIN deformarla.

    ¿Por qué no un simple ``cv2.resize(img, (416, 416))``?
        Porque estiraría la imagen: una lata alta y delgada se volvería
        ancha. El modelo aprendió las formas con su proporción real, así que
        deformarlas cambia lo que "ve". Letterbox escala manteniendo la
        proporción y rellena el sobrante con gris, como las franjas negras
        de una película panorámica en una televisión cuadrada.

    Parámetros
    ----------
    imagen : np.ndarray
        Imagen BGR de forma (alto, ancho, 3), tal como la entrega OpenCV.
    tam : int
        Lado mayor de destino (416 en este proyecto).
    stride : int
        Paso máximo de la red (32 en YOLO11). Las dimensiones finales deben
        ser múltiplo de este valor para que las capas de la red encajen.
    rectangular : bool
        True  → rellena solo lo mínimo para llegar a un múltiplo de 32
                (más rápido; es lo que hace Ultralytics con una sola imagen).
        False → rellena hasta un cuadrado ``tam × tam`` (necesario para
                juntar imágenes de distinto tamaño en un mismo lote).
    relleno : int
        Gris de relleno (114, el mismo que se usó en el entrenamiento).

    Devuelve
    --------
    (imagen_letterbox, parametros)
        ``parametros`` guarda la escala y el relleno aplicados; el
        posprocesamiento los necesita para regresar las cajas a la imagen
        original.
    """
    alto, ancho = imagen.shape[:2]

    # 1) Escala: la mayor posible sin que ningún lado pase de `tam`.
    escala = min(tam / alto, tam / ancho)
    nuevo_ancho = max(round(ancho * escala), 1)
    nuevo_alto = max(round(alto * escala), 1)

    # 2) Relleno necesario para llegar al tamaño de destino.
    relleno_w, relleno_h = tam - nuevo_ancho, tam - nuevo_alto
    if rectangular:
        # Solo lo justo para que cada lado sea múltiplo de 32.
        relleno_w, relleno_h = relleno_w % stride, relleno_h % stride

    # 3) El relleno se reparte a ambos lados para dejar la imagen centrada.
    #    (El -0.1 / +0.1 reproduce el redondeo exacto de Ultralytics.)
    relleno_w, relleno_h = relleno_w / 2, relleno_h / 2
    arriba, abajo = round(relleno_h - 0.1), round(relleno_h + 0.1)
    izquierda, derecha = round(relleno_w - 0.1), round(relleno_w + 0.1)

    if (ancho, alto) != (nuevo_ancho, nuevo_alto):
        imagen = cv2.resize(imagen, (nuevo_ancho, nuevo_alto), interpolation=cv2.INTER_LINEAR)
    imagen = cv2.copyMakeBorder(imagen, arriba, abajo, izquierda, derecha,
                                cv2.BORDER_CONSTANT, value=(relleno,) * 3)

    parametros = {"escala": escala, "arriba": arriba, "izquierda": izquierda,
                  "alto_original": alto, "ancho_original": ancho}
    return imagen, parametros


def a_tensor(imagenes: list[np.ndarray]) -> torch.Tensor:
    """Convierte imágenes letterbox (BGR, uint8) al tensor que espera la red.

    Tres transformaciones, las tres obligatorias porque así se entrenó:

    1. **BGR → RGB.** OpenCV lee los canales al revés (azul, verde, rojo).
       El modelo se entrenó con RGB. Si se omite, el cartón café se ve
       azulado para la red y la predicción empeora sin ningún error visible.
    2. **HWC → CHW.** OpenCV guarda (alto, ancho, canales); PyTorch espera
       (canales, alto, ancho). Además se agrega la dimensión de lote al
       frente: (lote, 3, alto, ancho).
    3. **0–255 → 0–1.** Los pesos se ajustaron con píxeles normalizados.

    Todas las imágenes de la lista deben tener la misma forma (por eso el
    procesamiento por lote usa letterbox cuadrado).
    """
    lote = np.stack(imagenes)                      # (N, H, W, 3) BGR uint8
    lote = lote[..., ::-1]                         # BGR → RGB
    lote = lote.transpose(0, 3, 1, 2)              # (N, 3, H, W)
    lote = np.ascontiguousarray(lote)              # memoria contigua para torch
    return torch.from_numpy(lote).float().div_(255.0)


# =============================================================================
# 3. FUNCIONES DE POSPROCESAMIENTO
# =============================================================================

def decodificar_y_filtrar(salida: torch.Tensor, umbral_conf: float, umbral_iou: float,
                          max_det: int) -> list[torch.Tensor]:
    """Convierte la salida cruda de YOLO en una lista corta de detecciones.

    ¿Qué sale de la red?
        Un tensor de forma (lote, 4 + n_clases, n_propuestas). Con una
        entrada de 416×320 hay 2 730 propuestas: una por cada celda de las
        tres rejillas de la red (52×40 + 26×20 + 13×10). Cada propuesta trae
        4 números de caja (centro x, centro y, ancho, alto) y una
        probabilidad por clase. Casi todas son fondo; varias decenas suelen
        caer sobre el mismo objeto.

    Pasos
    -----
    1. **Umbral de confianza.** Para cada propuesta se toma su clase más
       probable; se descartan las que no llegan a ``umbral_conf``.
    2. **Cambio de formato.** (centro, ancho, alto) → (x1, y1, x2, y2).
    3. **NMS (supresión de no máximos).** Entre cajas de la MISMA clase que
       se solapan más de ``umbral_iou`` se conserva solo la más segura.
       Así un objeto queda con una sola caja.

    Devuelve
    --------
    Una lista con un tensor por imagen, de forma (k, 6):
    ``[x1, y1, x2, y2, confianza, clase]`` en coordenadas de la imagen
    letterbox (todavía no de la original).
    """
    resultados = []
    # (lote, 4+nc, propuestas) → (lote, propuestas, 4+nc): una fila por propuesta
    salida = salida.transpose(1, 2)
    for propuestas in salida:
        cajas_cxcywh, puntajes = propuestas[:, :4], propuestas[:, 4:]

        # 1) Mejor clase de cada propuesta y filtro por confianza
        confianza, clase = puntajes.max(dim=1)
        mantener = confianza > umbral_conf
        cajas_cxcywh, confianza, clase = cajas_cxcywh[mantener], confianza[mantener], clase[mantener]

        # 2) (cx, cy, w, h) → (x1, y1, x2, y2)
        cajas = torchvision.ops.box_convert(cajas_cxcywh, in_fmt="cxcywh", out_fmt="xyxy")

        # 3) NMS por clase: batched_nms compara solo cajas con la misma
        #    etiqueta, de modo que una lata junto a un cartón no se eliminan
        #    entre sí aunque sus cajas se toquen.
        indices = torchvision.ops.batched_nms(cajas, confianza, clase, umbral_iou)[:max_det]
        resultados.append(torch.cat([cajas[indices],
                                     confianza[indices, None],
                                     clase[indices, None].float()], dim=1))
    return resultados


def a_coordenadas_originales(cajas: torch.Tensor, parametros: dict) -> torch.Tensor:
    """Deshace el letterbox: lleva las cajas a píxeles de la imagen original.

    La red vio la imagen reducida y con bordes grises. Para dibujar la caja
    sobre la foto original hay que restar el relleno y dividir entre la
    escala; después se recorta para que ninguna caja salga de la imagen.
    """
    cajas = cajas.clone()
    cajas[:, [0, 2]] -= parametros["izquierda"]
    cajas[:, [1, 3]] -= parametros["arriba"]
    cajas[:, :4] /= parametros["escala"]
    cajas[:, [0, 2]] = cajas[:, [0, 2]].clamp(0, parametros["ancho_original"])
    cajas[:, [1, 3]] = cajas[:, [1, 3]].clamp(0, parametros["alto_original"])
    return cajas


def limite_cpu_contenedor() -> float | None:
    """Núcleos de CPU que Docker le permite usar a este proceso (None = sin límite).

    Con ``docker run --cpus=1`` Docker no esconde los demás núcleos: el
    proceso los sigue "viendo" (``os.cpu_count()`` devuelve todos), pero el
    kernel solo le da tiempo de CPU equivalente a uno. El límite real se lee
    de los *cgroups* de Linux, en dos ubicaciones según la versión:

    * cgroups v2: ``/sys/fs/cgroup/cpu.max`` contiene "cuota periodo"
      (por ejemplo "100000 100000" = 1 núcleo; "max 100000" = sin límite).
    * cgroups v1: ``cpu.cfs_quota_us`` y ``cpu.cfs_period_us`` por separado.
    """
    try:
        cuota, periodo = Path("/sys/fs/cgroup/cpu.max").read_text().split()
        return None if cuota == "max" else int(cuota) / int(periodo)
    except (OSError, ValueError):
        pass
    try:
        cuota = int(Path("/sys/fs/cgroup/cpu/cpu.cfs_quota_us").read_text())
        periodo = int(Path("/sys/fs/cgroup/cpu/cpu.cfs_period_us").read_text())
        return None if cuota <= 0 else cuota / periodo
    except (OSError, ValueError):
        return None


# =============================================================================
# 4. LA CLASE DEL PIPELINE
# =============================================================================

class PipelineResiduos:
    """Pipeline completo: de un archivo de imagen a detecciones verificables.

    Se construye una sola vez (cargar el modelo es lo más lento) y después
    se reutiliza para tantas imágenes como se quiera.

    Métodos principales
    -------------------
    predecir(fuente)            Una imagen → Resultado
    predecir_lote(fuentes, n)   Varias imágenes en lotes de n → list[Resultado]
    procesar_carpeta(carpeta)   Todas las imágenes de una carpeta, con CSV
    procesar_video(ruta)        Fotograma a fotograma (tiempo real simulado)
    """

    # ------------------------------------------------------------------ init
    def __init__(self, ruta_config: str | Path = "config/config.yaml", **ajustes):
        """Lee la configuración, prepara los logs y carga el modelo.

        ``ajustes`` permite sobreescribir valores puntuales sin editar el
        YAML, por ejemplo ``PipelineResiduos(umbral_confianza=0.5)``.
        """
        self.ruta_config = Path(ruta_config).resolve()
        # La raíz del proyecto es la carpeta que contiene a config/
        self.raiz = self.ruta_config.parent.parent
        with open(self.ruta_config, encoding="utf-8") as f:
            cfg = yaml.safe_load(f)

        self.tam_entrada = int(ajustes.get("tam_entrada", cfg["preprocesamiento"]["tam_entrada"]))
        self.valor_relleno = int(cfg["preprocesamiento"]["valor_relleno"])
        self.umbral_conf = float(ajustes.get("umbral_confianza", cfg["posprocesamiento"]["umbral_confianza"]))
        self.umbral_iou = float(ajustes.get("umbral_iou_nms", cfg["posprocesamiento"]["umbral_iou_nms"]))
        self.max_det = int(cfg["posprocesamiento"]["max_detecciones"])
        self.clases = cfg["clases"]
        self.ext_imagen = {e.lower() for e in cfg["validacion_entrada"]["extensiones_imagen"]}
        self.ext_video = {e.lower() for e in cfg["validacion_entrada"]["extensiones_video"]}
        self.lado_minimo = int(cfg["validacion_entrada"]["lado_minimo_px"])
        self.dir_salida = self.raiz / cfg["salidas"]["carpeta"]
        self.guardar_anotadas = bool(cfg["salidas"]["guardar_imagenes_anotadas"])
        self.dispositivo = torch.device(cfg["modelo"]["dispositivo"])

        self.log = self._configurar_log(self.raiz / cfg["salidas"]["archivo_log"])
        self.hilos = self._ajustar_hilos(cfg.get("rendimiento", {}).get("hilos", "auto"))
        self.modelo, self.stride, self.info_modelo = self._cargar_modelo(self.raiz / cfg["modelo"]["ruta"])
        self._calentar()

    # ------------------------------------------------------------ registro
    @staticmethod
    def _configurar_log(ruta: Path) -> logging.Logger:
        """Bitácora en archivo: qué se procesó, cuándo, con qué resultado.

        En producción el log es la primera fuente para responder "¿qué pasó
        ayer a las 3 de la tarde?" (fase 9 del pipeline operativo).
        """
        ruta.parent.mkdir(parents=True, exist_ok=True)
        log = logging.getLogger("pipeline_residuos")
        log.setLevel(logging.INFO)
        if not any(isinstance(h, logging.FileHandler) and Path(h.baseFilename) == ruta
                   for h in log.handlers):
            manejador = logging.FileHandler(ruta, encoding="utf-8")
            manejador.setFormatter(logging.Formatter("%(asctime)s | %(levelname)-7s | %(message)s"))
            log.addHandler(manejador)
        return log

    # ------------------------------------------------------- hilos de CPU
    def _ajustar_hilos(self, ajuste) -> int:
        """Decide cuántos hilos usa PyTorch para la inferencia en CPU.

        Problema que resuelve (medido en la Actividad 4.2): dentro de un
        contenedor limitado con ``--cpus=1``, PyTorch ve todos los núcleos de
        la máquina y lanza un hilo por cada uno. Esos hilos compiten por el
        único núcleo permitido, el kernel los pausa a cada rato y la latencia
        se dispara. Ajustar los hilos al límite real lo evita.

        Valores de ``rendimiento.hilos`` en config.yaml (o de la variable de
        entorno ``PIPELINE_HILOS``, que tiene prioridad):

        * ``auto``  → si hay límite de CPU, un hilo por núcleo permitido;
                      si no lo hay, se deja la elección de PyTorch.
        * ``torch`` → no tocar nada (comportamiento original de PyTorch).
        * un número → exactamente esa cantidad de hilos.
        """
        ajuste = str(os.environ.get("PIPELINE_HILOS", ajuste)).strip().lower()
        if ajuste == "torch":
            n = torch.get_num_threads()
            self.log.info("Hilos de CPU: %d (elección de PyTorch, sin ajuste)", n)
            return n
        if ajuste == "auto":
            limite = limite_cpu_contenedor()
            if limite is None:
                n = torch.get_num_threads()
                self.log.info("Hilos de CPU: %d (sin límite de contenedor)", n)
                return n
            n = max(1, int(limite))
            motivo = f"límite del contenedor: {limite:g} CPU"
        else:
            n = max(1, int(ajuste))
            motivo = "fijado en la configuración"
        torch.set_num_threads(n)
        self.log.info("Hilos de CPU: %d (%s)", n, motivo)
        return n

    # ------------------------------------------------------- carga del modelo
    def _cargar_modelo(self, ruta: Path):
        """Carga los pesos y deja la red lista para inferencia.

        Se valida que el archivo exista ANTES de intentar abrirlo, para dar un
        mensaje claro en lugar de un error interno de PyTorch.
        """
        if not ruta.exists():
            raise FileNotFoundError(
                f"No se encontró el modelo en {ruta}. Revisa 'modelo.ruta' en config.yaml.")
        # Ultralytics solo se usa para LEER el archivo .pt (que guarda la
        # arquitectura y los pesos juntos). La inferencia la hacemos nosotros.
        from ultralytics import YOLO
        envoltura = YOLO(str(ruta))
        red = envoltura.model.to(self.dispositivo).float()
        red.eval()                                       # sin dropout ni actualización de BatchNorm
        red = red.fuse(verbose=False) if hasattr(red, "fuse") else red  # une Conv+BN: misma salida, más rápido

        # Verificación de coherencia: las clases del modelo deben coincidir
        # con las del archivo de configuración, en el mismo orden.
        nombres_modelo = [envoltura.names[i] for i in range(len(envoltura.names))]
        nombres_config = [c["id"] for c in self.clases]
        if nombres_modelo != nombres_config:
            raise ValueError(f"Las clases del modelo {nombres_modelo} no coinciden con config.yaml {nombres_config}")

        info = {"archivo": ruta.name, "clases": nombres_modelo,
                "parametros": sum(p.numel() for p in red.parameters()),
                "tam_entrenamiento": envoltura.ckpt.get("train_args", {}).get("imgsz") if envoltura.ckpt else None}
        if info["tam_entrenamiento"] and info["tam_entrenamiento"] != self.tam_entrada:
            # No se detiene la ejecución (puede ser un experimento a propósito),
            # pero queda la advertencia en la bitácora.
            self.log.warning("tam_entrada=%s difiere del tamaño de entrenamiento (%s)",
                             self.tam_entrada, info["tam_entrenamiento"])
        self.log.info("Modelo cargado: %s | %s parámetros | clases %s",
                      ruta.name, f"{info['parametros']:,}", nombres_modelo)
        return red, int(red.stride.max()), info

    def _calentar(self, repeticiones: int = 2):
        """Primera inferencia "de prueba".

        La primera pasada por la red es más lenta porque PyTorch reserva
        memoria y prepara sus rutinas. Si no se hace aquí, esa lentitud cae
        sobre la primera imagen real y distorsiona las mediciones.
        """
        falso = torch.zeros(1, 3, self.tam_entrada, self.tam_entrada, device=self.dispositivo)
        with torch.inference_mode():
            for _ in range(repeticiones):
                self.modelo(falso)

    # ------------------------------------------------------ validar entrada
    def validar_imagen(self, fuente) -> np.ndarray:
        """Comprueba que la entrada sea una imagen utilizable y la devuelve en BGR.

        Acepta una ruta (str o Path) o un arreglo NumPy ya cargado. Lanza
        ``ValueError`` con un mensaje claro si algo está mal; el que llama
        decide si detenerse (una imagen) o seguir con la siguiente (lote).
        """
        if isinstance(fuente, np.ndarray):
            imagen = fuente
        else:
            ruta = Path(fuente)
            if not ruta.exists():
                raise ValueError(f"no existe el archivo: {ruta}")
            if ruta.suffix.lower() not in self.ext_imagen:
                raise ValueError(f"extensión no soportada: {ruta.suffix}")
            imagen = cv2.imread(str(ruta), cv2.IMREAD_COLOR)
            if imagen is None:
                raise ValueError(f"archivo dañado o no es una imagen: {ruta.name}")
        if imagen.ndim == 2:                          # escala de grises → 3 canales
            imagen = cv2.cvtColor(imagen, cv2.COLOR_GRAY2BGR)
        if imagen.ndim != 3 or imagen.shape[2] not in (3, 4):
            raise ValueError(f"forma de imagen no válida: {imagen.shape}")
        if imagen.shape[2] == 4:                      # PNG con transparencia → quitar alfa
            imagen = cv2.cvtColor(imagen, cv2.COLOR_BGRA2BGR)
        if min(imagen.shape[:2]) < self.lado_minimo:
            raise ValueError(f"imagen demasiado pequeña: {imagen.shape[1]}×{imagen.shape[0]} px")
        if imagen.dtype != np.uint8:
            raise ValueError(f"tipo de dato no soportado: {imagen.dtype} (se espera uint8)")
        return imagen

    # -------------------------------------------------- etapas del pipeline
    def preprocesar(self, imagenes: list[np.ndarray], rectangular: bool = True):
        """Letterbox + conversión a tensor para una o varias imágenes."""
        letterboxes, parametros = [], []
        for img in imagenes:
            lb, p = letterbox(img, self.tam_entrada, self.stride, rectangular, self.valor_relleno)
            letterboxes.append(lb)
            parametros.append(p)
        return a_tensor(letterboxes).to(self.dispositivo), parametros

    def inferir(self, tensor: torch.Tensor) -> torch.Tensor:
        """Pasa el tensor por la red. ``inference_mode`` desactiva el cálculo
        de gradientes, que solo sirve para entrenar y gasta memoria y tiempo."""
        with torch.inference_mode():
            salida = self.modelo(tensor)
        # En modo evaluación la red devuelve (predicciones, mapas internos);
        # solo nos interesan las predicciones.
        return salida[0] if isinstance(salida, (list, tuple)) else salida

    def posprocesar(self, salida: torch.Tensor, parametros: list[dict]) -> list[list[Deteccion]]:
        """Umbral + NMS + regreso a coordenadas originales + nombres legibles."""
        por_imagen = decodificar_y_filtrar(salida, self.umbral_conf, self.umbral_iou, self.max_det)
        todas = []
        for filas, p in zip(por_imagen, parametros):
            filas = a_coordenadas_originales(filas, p).cpu().numpy()
            dets = []
            for x1, y1, x2, y2, conf, cls in filas:
                c = self.clases[int(cls)]
                dets.append(Deteccion(int(cls), c["id"], c["nombre"], round(float(conf), 4),
                                      [round(float(v), 1) for v in (x1, y1, x2, y2)]))
            todas.append(dets)
        return todas

    # ------------------------------------------------------- uso de alto nivel
    def predecir(self, fuente, rectangular: bool = True, nombre: str | None = None) -> Resultado:
        """Procesa UNA imagen y mide cada etapa.

        ``fuente`` puede ser una ruta o un arreglo BGR. Si la entrada no es
        válida se lanza ``ValueError`` (con una imagen suelta conviene
        enterarse de inmediato). ``nombre`` identifica la imagen en la
        bitácora cuando llega como arreglo (por ejemplo, un fotograma).
        """
        t0 = time.perf_counter()
        imagen = self.validar_imagen(fuente)
        t1 = time.perf_counter()
        tensor, params = self.preprocesar([imagen], rectangular)
        t2 = time.perf_counter()
        salida = self.inferir(tensor)
        t3 = time.perf_counter()
        dets = self.posprocesar(salida, params)[0]
        t4 = time.perf_counter()

        if nombre is None:
            nombre = str(fuente) if isinstance(fuente, (str, Path)) else "arreglo"
        res = Resultado(str(nombre), imagen.shape[1], imagen.shape[0], dets,
                        {"validacion": (t1 - t0) * 1e3, "preprocesamiento": (t2 - t1) * 1e3,
                         "inferencia": (t3 - t2) * 1e3, "posprocesamiento": (t4 - t3) * 1e3})
        self.log.info("imagen %s | %d detecciones %s | %.1f ms", Path(str(nombre)).name, len(dets),
                      [f"{d.nombre}:{d.confianza:.2f}" for d in dets], res.latencia_total_ms)
        return res

    def predecir_lote(self, fuentes: list, tam_lote: int = 8,
                      cuadrado: bool | None = None) -> list[Resultado]:
        """Procesa varias imágenes agrupándolas en lotes.

        ¿Por qué lotes? Cada llamada a la red tiene un costo fijo (preparar
        operaciones, mover memoria). En un lote ese costo se paga una vez por
        cada ``tam_lote`` imágenes.

        Condición: todas las imágenes de un lote deben llegar a la red con la
        MISMA forma. ``cuadrado`` decide cómo se logra:

        * ``None`` (recomendado): si todas las imágenes del grupo miden lo
          mismo, se usa el letterbox rectangular, idéntico al del modo
          individual; si hay tamaños mezclados, se usa el cuadrado 416×416.
          Es la misma regla que aplica Ultralytics.
        * ``True``: siempre cuadrado (solo para experimentar; el notebook
          muestra que cambia algunas predicciones).

        Una imagen inválida no detiene el lote: se registra el error en su
        Resultado y en la bitácora, y se continúa con las demás.
        """
        resultados: list[Resultado] = []
        for inicio in range(0, len(fuentes), tam_lote):
            grupo = fuentes[inicio:inicio + tam_lote]
            validas, nombres = [], []
            t0 = time.perf_counter()
            for f in grupo:
                try:
                    validas.append(self.validar_imagen(f))
                    nombres.append(str(f))
                except ValueError as e:
                    self.log.error("lote | %s | %s", Path(str(f)).name, e)
                    resultados.append(Resultado(str(f), 0, 0, error=str(e)))
            if not validas:
                continue
            t1 = time.perf_counter()
            misma_forma = len({img.shape for img in validas}) == 1
            usar_cuadrado = (not misma_forma) if cuadrado is None else cuadrado
            tensor, params = self.preprocesar(validas, rectangular=not usar_cuadrado)
            t2 = time.perf_counter()
            salida = self.inferir(tensor)
            t3 = time.perf_counter()
            dets = self.posprocesar(salida, params)
            t4 = time.perf_counter()
            n = len(validas)
            # Los tiempos del lote se reparten entre sus imágenes (costo por imagen)
            tiempos = {"validacion": (t1 - t0) * 1e3 / n, "preprocesamiento": (t2 - t1) * 1e3 / n,
                       "inferencia": (t3 - t2) * 1e3 / n, "posprocesamiento": (t4 - t3) * 1e3 / n}
            for nombre, img, d in zip(nombres, validas, dets):
                resultados.append(Resultado(nombre, img.shape[1], img.shape[0], d, dict(tiempos)))
            self.log.info("lote de %d imágenes (%s) | %.1f ms por imagen", n,
                          "cuadrado" if usar_cuadrado else "rectangular", sum(tiempos.values()))
        return resultados

    def procesar_carpeta(self, carpeta: str | Path, tam_lote: int = 8,
                         nombre_csv: str = "resultados_lote.csv") -> list[Resultado]:
        """Todas las imágenes de una carpeta → CSV de resultados (+ imágenes anotadas)."""
        carpeta = Path(carpeta)
        if not carpeta.is_dir():
            raise ValueError(f"no es una carpeta: {carpeta}")
        rutas = sorted(p for p in carpeta.iterdir() if p.suffix.lower() in self.ext_imagen)
        self.log.info("carpeta %s | %d imágenes", carpeta, len(rutas))
        resultados = self.predecir_lote(rutas, tam_lote)
        self.guardar_csv(resultados, self.dir_salida / nombre_csv)
        if self.guardar_anotadas:
            destino = self.dir_salida / "anotadas"
            destino.mkdir(parents=True, exist_ok=True)
            for r in resultados:
                if r.error is None:
                    img = cv2.imread(r.fuente)
                    cv2.imwrite(str(destino / Path(r.fuente).name), self.dibujar(img, r.detecciones))
        return resultados

    def procesar_video(self, ruta: str | Path, guardar: str | Path | None = None,
                       cada_n: int = 1, max_fotogramas: int | None = None) -> Iterator[tuple[int, Resultado]]:
        """Tiempo real SIMULADO: lee un video fotograma a fotograma.

        Es exactamente lo que ocurriría con una cámara: cada fotograma llega,
        se procesa y se descarta. No se pueden juntar fotogramas en lotes sin
        agregar retraso, así que aquí la latencia por imagen es lo que manda.

        Es un *generador*: entrega ``(número_de_fotograma, Resultado)`` a
        medida que procesa, para que quien lo use mida, grafique o muestre
        en pantalla sin esperar a que termine el video.

        ``cada_n`` permite procesar 1 de cada n fotogramas (estrategia común
        cuando el equipo no alcanza la velocidad de la cámara).
        """
        ruta = Path(ruta)
        if not ruta.exists() or ruta.suffix.lower() not in self.ext_video:
            raise ValueError(f"video no encontrado o formato no soportado: {ruta}")
        captura = cv2.VideoCapture(str(ruta))   # OpenCV aplica la rotación del celular
        if not captura.isOpened():
            raise ValueError(f"no se pudo abrir el video: {ruta}")
        fps = captura.get(cv2.CAP_PROP_FPS) or 30.0
        escritor = None
        self.log.info("video %s | %.0f fps de origen | procesando 1 de cada %d", ruta.name, fps, cada_n)
        n = 0
        try:
            while True:
                ok, fotograma = captura.read()
                if not ok or (max_fotogramas and n >= max_fotogramas):
                    break
                n += 1
                if (n - 1) % cada_n:
                    continue
                res = self.predecir(fotograma, nombre=f"{ruta.name}#{n}")
                if guardar:
                    if escritor is None:
                        Path(guardar).parent.mkdir(parents=True, exist_ok=True)
                        alto, ancho = fotograma.shape[:2]
                        escritor = cv2.VideoWriter(str(guardar), cv2.VideoWriter_fourcc(*"mp4v"),
                                                   fps / cada_n, (ancho, alto))
                    escritor.write(self.dibujar(fotograma, res.detecciones, res.latencia_total_ms))
                yield n, res
        finally:
            captura.release()
            if escritor is not None:
                escritor.release()

    # ------------------------------------------------------------- salidas
    def dibujar(self, imagen: np.ndarray, detecciones: Iterable[Deteccion],
                latencia_ms: float | None = None) -> np.ndarray:
        """Dibuja cajas y etiquetas sobre una COPIA de la imagen (no la altera)."""
        lienzo = imagen.copy()
        grosor = max(2, round(min(lienzo.shape[:2]) / 250))
        escala_txt = max(0.5, min(lienzo.shape[:2]) / 700)
        for d in detecciones:
            color = tuple(int(v) for v in self.clases[d.clase_id]["color_bgr"])
            x1, y1, x2, y2 = map(int, d.caja)
            cv2.rectangle(lienzo, (x1, y1), (x2, y2), color, grosor)
            # OpenCV no dibuja acentos con sus fuentes básicas: se usa el id interno
            texto = f"{d.clase} {d.confianza:.2f}"
            (tw, th), _ = cv2.getTextSize(texto, cv2.FONT_HERSHEY_SIMPLEX, escala_txt, grosor)
            y_txt = max(y1, th + 8)
            cv2.rectangle(lienzo, (x1, y_txt - th - 8), (x1 + tw + 6, y_txt), color, -1)
            cv2.putText(lienzo, texto, (x1 + 3, y_txt - 5), cv2.FONT_HERSHEY_SIMPLEX,
                        escala_txt, (255, 255, 255), grosor, cv2.LINE_AA)
        if latencia_ms is not None:
            cv2.putText(lienzo, f"{latencia_ms:.0f} ms", (10, lienzo.shape[0] - 15),
                        cv2.FONT_HERSHEY_SIMPLEX, escala_txt, (255, 255, 255), grosor, cv2.LINE_AA)
        return lienzo

    @staticmethod
    def guardar_json(resultado: Resultado, ruta: str | Path):
        """Un resultado → archivo JSON legible (para una API o un registro)."""
        Path(ruta).parent.mkdir(parents=True, exist_ok=True)
        with open(ruta, "w", encoding="utf-8") as f:
            json.dump(resultado.a_dict(), f, ensure_ascii=False, indent=2)

    @staticmethod
    def guardar_csv(resultados: list[Resultado], ruta: str | Path):
        """Varios resultados → CSV, una fila por detección (o por imagen sin detecciones)."""
        Path(ruta).parent.mkdir(parents=True, exist_ok=True)
        with open(ruta, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["archivo", "clase", "nombre", "confianza", "x1", "y1", "x2", "y2",
                        "latencia_ms", "error"])
            for r in resultados:
                archivo = Path(r.fuente).name
                if r.error:
                    w.writerow([archivo, "", "", "", "", "", "", "", "", r.error])
                elif not r.detecciones:
                    w.writerow([archivo, "", "sin detección", "", "", "", "", "",
                                round(r.latencia_total_ms, 2), ""])
                for d in r.detecciones:
                    w.writerow([archivo, d.clase, d.nombre, d.confianza, *d.caja,
                                round(r.latencia_total_ms, 2), ""])
