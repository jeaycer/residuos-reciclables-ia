# Detector de residuos reciclables — Paquete de entrega

**Visión Inteligente · Maestría en Inteligencia Artificial · TecNM Virtual**
Jesús E. Ayuso Cervera · Unidad 4 · Actividad 4.2 (Empaquetado y despliegue)

Sistema que detecta **cartón, metal y plástico** en imágenes y video con un modelo
YOLO11n entrenado en el proyecto integrador (Actividad 3.3). Este paquete
contiene todo lo necesario para instalarlo y ejecutarlo en otra computadora,
con Docker o sin él.

---

## 1. Contenido del paquete

| Ruta | Qué es |
|---|---|
| `Dockerfile` | Receta para construir la imagen del contenedor |
| `requirements.txt` | Dependencias de Python con versiones fijas |
| `config/config.yaml` | Parámetros: tamaño de entrada, umbrales, hilos, rutas |
| `models/modelo_residuos_ampliado.pt` | Modelo entrenado (YOLO11n, 5.5 MB) |
| `src/pipeline.py` | El pipeline: validación → preprocesamiento → inferencia → posprocesamiento → salida |
| `src/detectar.py` | Programa principal (uso desde la terminal) |
| `src/medir_rendimiento.py` | Medición de rendimiento del entorno actual |
| `src/comparar_rendimiento.py` | Tabla comparativa de varias mediciones |
| `scripts/instalar_nativo.sh` | Instalación sin Docker |
| `scripts/desplegar_y_medir.sh` | Construcción, prueba y medición en Docker, con evidencia |
| `data/ejemplos/` | 7 imágenes de prueba y un archivo dañado a propósito |
| `data/prueba/` | 90 imágenes para medir el rendimiento por lote |
| `data/video/residuos_celular.mp4` | Video propio para el tiempo real simulado |

## 2. Requisitos

* **Windows 10/11 con WSL2** (Ubuntu 22.04 o 24.04), o cualquier Linux x86-64.
* **Docker Desktop** con la integración de WSL activada
  (*Settings → Resources → WSL Integration → activar tu Ubuntu*), para la opción A.
* **Python 3.12** con `venv` (la versión probada), para la opción B.
* 4 GB de RAM libres y unos 3 GB de disco. No se necesita GPU.

> **Importante:** trabaja dentro del sistema de archivos de Ubuntu (por ejemplo
> `~/proyectos/paquete_residuos`) y no en `/mnt/c/...`. Desde `/mnt/c` Docker
> copia los archivos mucho más lento y pueden fallar los permisos.

## 3. Opción A — Instalación con Docker (recomendada)

```bash
cd ~/proyectos/paquete_residuos
docker build -t residuos:1.0 .          # la primera vez tarda 5–10 min (~1 GB de descarga)
docker run --rm residuos:1.0            # demo: procesa data/ejemplos
```

Si la demo muestra 7 imágenes procesadas y 1 con error (el archivo dañado a
propósito), la instalación es correcta.

### Usar el contenedor con tus propios archivos

Un contenedor está aislado: no ve las carpetas de tu computadora ni deja ahí sus
resultados, salvo que se le **monte un volumen** con `-v carpeta_del_host:carpeta_del_contenedor`.

```bash
mkdir -p resultados mis_fotos            # pon tus imágenes en mis_fotos/

# Procesar tus fotos y recibir los resultados en ./resultados
docker run --rm --user "$(id -u):$(id -g)" \
  -v "$PWD/mis_fotos:/app/entrada" -v "$PWD/resultados:/app/outputs" \
  residuos:1.0 --carpeta /app/entrada

# Una imagen del paquete
docker run --rm --user "$(id -u):$(id -g)" -v "$PWD/resultados:/app/outputs" \
  residuos:1.0 --imagen data/ejemplos/caja_celular.jpg

# Tiempo real simulado con el video, guardando el video anotado
docker run --rm --user "$(id -u):$(id -g)" -v "$PWD/resultados:/app/outputs" \
  residuos:1.0 --video data/video/residuos_celular.mp4 --guardar-video
```

`--user "$(id -u):$(id -g)"` hace que los archivos generados sean de tu usuario y no de root.

### Simular un dispositivo edge

Docker puede limitar los recursos del contenedor para imitar un equipo pequeño
(una Raspberry Pi, una mini PC junto a una banda transportadora):

```bash
docker run --rm --cpus=1 --memory=1g residuos:1.0 --video data/video/residuos_celular.mp4
```

Esto simula **menos recursos**, no otra arquitectura: un dispositivo ARM real
necesitaría construir la imagen para ARM (`docker buildx build --platform linux/arm64`).

## 4. Opción B — Instalación sin Docker (entorno virtual)

```bash
cd ~/proyectos/paquete_residuos
bash scripts/instalar_nativo.sh          # crea .venv/ e instala todo
source .venv/bin/activate                # en cada terminal nueva
python src/detectar.py --carpeta data/ejemplos
```

El script instala PyTorch para CPU (sin las librerías de NVIDIA) y OpenCV sin
interfaz gráfica, igual que el Dockerfile, para que ambos entornos sean idénticos.

## 5. Uso del programa

`detectar.py` tiene tres modos (se elige uno):

| Modo | Ejemplo | Resultado |
|---|---|---|
| Imagen | `--imagen foto.jpg` | Detecciones en pantalla, `foto.json` y `foto_anotada.jpg` |
| Carpeta | `--carpeta fotos/ --lote 8` | `resultados_lote.csv` e imágenes anotadas |
| Video | `--video clip.mp4 --guardar-video` | Latencia por fotograma y video anotado |

Opciones adicionales: `--conf 0.5` (umbral de confianza), `--cada-n 2` (en video,
procesar 1 de cada 2 fotogramas), `--config otro.yaml`. Ayuda completa:
`python src/detectar.py --help` o `docker run --rm residuos:1.0 --help`.

Cada ejecución deja una línea por imagen en `outputs/logs/pipeline.log`.

## 6. Medición de rendimiento y evidencia

```bash
bash scripts/desplegar_y_medir.sh
```

Construye la imagen, ejecuta la demo, prueba imagen, video y manejo de errores, y
mide el rendimiento en varios entornos (nativo si existe `.venv/`, contenedor sin
límites, edge con 2 CPU/2 GB y con 1 CPU/1 GB). Todo queda en
`evidencia/<fecha_hora>/`, incluida la tabla `rendimiento/comparacion.md`.

## 7. Solución de problemas

| Síntoma | Causa probable | Solución |
|---|---|---|
| `Cannot connect to the Docker daemon` | Docker Desktop cerrado o sin integración WSL | Abrir Docker Desktop y activar *WSL Integration* para Ubuntu |
| `permission denied` al escribir en `resultados/` | El contenedor corre con otro usuario | Agregar `--user "$(id -u):$(id -g)"` |
| `ERROR: no existe el archivo` dentro de Docker | Se pasó una ruta del host sin montar volumen | Montar la carpeta con `-v` y usar la ruta del contenedor (`/app/entrada/...`) |
| `ImportError: libGL.so.1` (instalación nativa) | Se instaló `opencv-python` con interfaz gráfica | Repetir el paso 3 de `requirements.txt` (OpenCV *headless*) |
| El contenedor termina con código 137 | Se quedó sin memoria (límite `--memory`) | Subir el límite o procesar con lotes más pequeños |
| Detecciones raras o ninguna | Imágenes muy distintas a las del entrenamiento o tamaño de entrada cambiado | Mantener `tam_entrada: 416` en `config.yaml`; ver limitaciones abajo |
| La construcción repite la descarga de PyTorch | Se modificó una línea anterior a la instalación en el Dockerfile | Normal: Docker rehace las capas desde el primer cambio |

## 8. Limitaciones conocidas

* El modelo se entrenó con 210 imágenes de TrashNet (fondo claro, un objeto por
  foto). Con fondos, iluminación o escenas muy distintas, el desempeño baja.
* Clase más débil: cartón (mAP@50 de 0.30 en la prueba extendida de la 3.3).
* En botellas, la caja tiende a cubrir solo la etiqueta.
* El modo video procesa cada fotograma por separado (sin seguimiento entre fotogramas).

---
Imágenes de prueba: TrashNet (Yang y Thung, 2016), github.com/garythung/trashnet.
# residuos-reciclables-ia
# residuos-reciclables-ia
