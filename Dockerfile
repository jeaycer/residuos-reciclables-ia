# =============================================================================
#  Dockerfile — Detector de residuos reciclables (YOLO11n)
#  Visión Inteligente · Maestría en IA · Unidad 4 · Actividad 4.2
# =============================================================================
#  Un Dockerfile es una RECETA. `docker build` la sigue paso a paso y produce
#  una IMAGEN (un paquete cerrado con sistema, Python, librerías, código y
#  modelo). `docker run` arranca un CONTENEDOR a partir de esa imagen.
#
#  Cada instrucción crea una "capa". Docker guarda las capas en caché y solo
#  rehace las que cambiaron y las que vienen después. Por eso el orden importa:
#  lo que casi nunca cambia (sistema, librerías) va arriba y lo que cambia
#  seguido (nuestro código) va abajo. Si editas pipeline.py, Docker NO vuelve
#  a descargar PyTorch.
#
#  Construir:  docker build -t residuos:1.0 .
#  Ejecutar:   docker run --rm residuos:1.0                      (demo)
#              docker run --rm residuos:1.0 --imagen data/ejemplos/metal83.jpg
# =============================================================================

# --- 1. Imagen base ----------------------------------------------------------
# Python 3.12 (la misma versión del entorno de desarrollo en WSL) sobre Debian
# 12 "bookworm" en su variante "slim": solo lo indispensable, sin compiladores
# ni documentación. Se fija la versión de Debian (bookworm) para que la imagen
# no cambie sola cuando la etiqueta genérica "slim" pase a una Debian nueva.
ARG BASE_IMAGE=python:3.12-slim-bookworm
FROM ${BASE_IMAGE}

# --- 2. Variables de entorno -------------------------------------------------
# PYTHONDONTWRITEBYTECODE: no generar archivos .pyc dentro de la imagen.
# PYTHONUNBUFFERED: que los print() salgan de inmediato en `docker logs`.
# PIP_NO_CACHE_DIR: no guardar descargas de pip (la imagen pesa menos).
# YOLO_CONFIG_DIR / MPLCONFIGDIR: carpetas para la configuración de
#   Ultralytics y Matplotlib fuera de la carpeta personal, para que el
#   contenedor funcione con cualquier usuario (--user).
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    YOLO_CONFIG_DIR=/app/.config \
    MPLCONFIGDIR=/tmp/matplotlib

WORKDIR /app

# --- 3. PyTorch para CPU -----------------------------------------------------
# Se instala ANTES que el resto y desde el índice "cpu" de PyTorch. El paquete
# genérico de PyPI incluye las librerías de NVIDIA CUDA (varios GB) que en un
# equipo sin GPU nunca se usarían. TORCH_INDEX se puede cambiar al construir
# (--build-arg) para otra variante, por ejemplo una con soporte de GPU.
ARG TORCH_INDEX=https://download.pytorch.org/whl/cpu
RUN pip install --index-url ${TORCH_INDEX} torch==2.15.0 torchvision==0.29.2

# --- 4. Resto de las dependencias --------------------------------------------
# Primero se copia SOLO requirements.txt: mientras no cambie, esta capa sale
# de la caché aunque cambie el código.
#
# OpenCV: Ultralytics instala "opencv-python", que necesita librerías gráficas
# del sistema (libGL) que la imagen slim no trae. Como el contenedor no abre
# ventanas, se reemplaza por "opencv-python-headless" (misma librería, sin
# interfaz gráfica). Se desinstalan ambas y se reinstala solo la headless,
# porque las dos escriben en la misma carpeta cv2/.
COPY requirements.txt .
RUN pip install -r requirements.txt \
 && pip uninstall -y opencv-python opencv-python-headless \
 && pip install --no-deps "opencv-python-headless==5.0.0.93" \
 && python -c "import ultralytics, cv2, torch; print('torch', torch.__version__, '| cv2', cv2.__version__)"
# La última línea verifica que todo importe y, de paso, deja creada la
# configuración de Ultralytics para que no se genere en cada ejecución.

# --- 5. Aplicación -----------------------------------------------------------
# Código, configuración, modelo y datos de ejemplo. Lo que no debe entrar en la
# imagen (salidas, entornos virtuales, evidencia) está en .dockerignore.
COPY config/ config/
COPY models/ models/
COPY data/ data/
COPY src/ src/

# --- 6. Usuario sin privilegios ---------------------------------------------
# Por seguridad el proceso no corre como root: si alguien lograra abusar de la
# aplicación, no tendría control del contenedor. Solo outputs/ es escribible.
RUN useradd --create-home --uid 1000 app \
 && mkdir -p outputs \
 && chown -R app:app outputs /app/.config \
 && chmod -R a+rwX outputs /app/.config
USER app

# --- 7. Comando de arranque --------------------------------------------------
# ENTRYPOINT fija el programa; CMD da los argumentos por defecto (la demo con
# las imágenes de ejemplo). Lo que se escriba después del nombre de la imagen
# en `docker run` reemplaza a CMD, por ejemplo:
#   docker run --rm residuos:1.0 --video data/video/residuos_celular.mp4
ENTRYPOINT ["python", "src/detectar.py"]
CMD ["--carpeta", "data/ejemplos", "--lote", "4"]
