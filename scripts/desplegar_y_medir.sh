#!/usr/bin/env bash
# =============================================================================
#  desplegar_y_medir.sh — Despliegue en contenedor + medición de rendimiento
#  Visión Inteligente · Maestría en IA · Unidad 4 · Actividad 4.2
# =============================================================================
#  Hace, en orden y sin intervención, todo lo que pide la actividad y guarda la
#  EVIDENCIA en evidencia/<fecha_hora>/:
#
#    0. Datos del sistema (para saber en qué equipo se midió)
#    1. Construye la imagen Docker y registra tiempo y tamaño
#    2. Ejecuta la demo por defecto dentro del contenedor
#    3. Procesa una imagen y un video, sacando los resultados al host
#    4. Comprueba el manejo de errores dentro del contenedor
#    5. Mide el rendimiento en 4 o 5 entornos:
#         nativo         → sin Docker (solo si existe .venv/)
#         contenedor     → Docker sin límites
#         edge_2cpu_2gb  → Docker limitado a 2 núcleos y 2 GB de RAM
#         edge_1cpu_1gb  → Docker limitado a 1 núcleo y 1 GB de RAM
#         edge_1cpu_1gb_sin_ajuste → igual, sin ajustar los hilos de PyTorch
#    6. Arma la tabla comparativa (comparacion.md)
#
#  Uso (en WSL/Ubuntu, desde la carpeta raíz del paquete):
#      bash scripts/desplegar_y_medir.sh
#
#  Tarda entre 10 y 25 minutos; la primera construcción descarga ~1 GB.
# =============================================================================
set -uo pipefail       # sin -e: si una medición falla, se registra y se sigue

cd "$(dirname "$0")/.."
IMAGEN="residuos:1.0"
EVID="evidencia/$(date +%Y%m%d_%H%M%S)"
mkdir -p "$EVID/salidas" "$EVID/rendimiento"
export BUILDKIT_PROGRESS=plain                 # registro de construcción completo
USUARIO="$(id -u):$(id -g)"                    # así los archivos generados son tuyos

# Todo lo que aparezca en pantalla se guarda también en registro_completo.txt
exec > >(tee -a "$EVID/registro_completo.txt") 2>&1

paso() {
  echo
  echo "======================================================================"
  echo "  $1"
  echo "======================================================================"
}

# ----------------------------------------------------------------------------
paso "0. Sistema"
date
echo "Equipo: $(uname -srm)"
echo "Núcleos lógicos: $(nproc)"
free -h | head -2
if ! docker info >/dev/null 2>&1; then
  echo
  echo "ERROR: Docker no responde desde WSL."
  echo "  1) Abre Docker Desktop en Windows y espera a que diga 'Engine running'."
  echo "  2) Settings > Resources > WSL Integration: activa tu distribución de Ubuntu."
  exit 1
fi
docker version --format 'Docker cliente {{.Client.Version}} | servidor {{.Server.Version}} ({{.Server.Os}}/{{.Server.Arch}})'
docker info --format 'Docker ve: {{.NCPU}} CPU, {{.MemTotal}} bytes de RAM'

# ----------------------------------------------------------------------------
paso "1. Construcción de la imagen ($IMAGEN)"
t0=$(date +%s)
if ! docker build -t "$IMAGEN" . ; then
  echo "ERROR: la construcción falló. El detalle está arriba y en $EVID/registro_completo.txt"
  exit 1
fi
t1=$(date +%s)
echo "Tiempo de construcción: $((t1 - t0)) s"
TAM=$(docker image inspect "$IMAGEN" --format '{{.Size}}')
echo "Tamaño de la imagen: $((TAM / 1024 / 1024)) MB"
docker history "$IMAGEN" > "$EVID/capas_de_la_imagen.txt"
echo "Capas de la imagen guardadas en $EVID/capas_de_la_imagen.txt"

# ----------------------------------------------------------------------------
paso "2. Demo por defecto: docker run --rm $IMAGEN"
t0=$(date +%s.%N)
docker run --rm "$IMAGEN"
t1=$(date +%s.%N)
echo "Tiempo total del contenedor (arranque + carga + 7 imágenes): $(awk "BEGIN{printf \"%.1f\", $t1 - $t0}") s"

# ----------------------------------------------------------------------------
paso "3. Resultados fuera del contenedor (volumen montado en /app/outputs)"
docker run --rm --user "$USUARIO" -v "$PWD/$EVID/salidas:/app/outputs" \
  "$IMAGEN" --imagen data/ejemplos/caja_celular.jpg
docker run --rm --user "$USUARIO" -v "$PWD/$EVID/salidas:/app/outputs" \
  "$IMAGEN" --video data/video/residuos_celular.mp4 --guardar-video
echo "Archivos generados en el host:"
ls -la "$EVID/salidas"

# ----------------------------------------------------------------------------
paso "4. Manejo de errores dentro del contenedor"
docker run --rm "$IMAGEN" --imagen data/no_existe.jpg
echo "Código de salida: $?  (1 = error controlado, como se espera)"

# ----------------------------------------------------------------------------
paso "5. Medición de rendimiento"
medir_docker() {          # $1 = etiqueta; el resto = límites de recursos para docker run
  local etiqueta="$1"; shift
  echo
  echo ">>> $etiqueta  (límites: ${*:-ninguno})"
  docker run --rm "$@" --user "$USUARIO" -v "$PWD/$EVID/rendimiento:/app/outputs" \
    --entrypoint python "$IMAGEN" src/medir_rendimiento.py --etiqueta "$etiqueta" --salida /app/outputs
  local rc=$?
  if [ $rc -eq 137 ]; then
    echo "!!! El contenedor $etiqueta fue detenido por falta de memoria (código 137)."
  elif [ $rc -ne 0 ]; then
    echo "!!! La medición $etiqueta terminó con código $rc."
  fi
}

if [ -x .venv/bin/python ]; then
  echo ">>> nativo  (sin Docker, entorno .venv)"
  .venv/bin/python src/medir_rendimiento.py --etiqueta nativo --salida "$EVID/rendimiento"
else
  echo ">>> nativo: omitido (ejecuta antes scripts/instalar_nativo.sh para incluirlo)"
fi
medir_docker contenedor
medir_docker edge_2cpu_2gb --cpus=2 --memory=2g --memory-swap=2g
medir_docker edge_1cpu_1gb --cpus=1 --memory=1g --memory-swap=1g
# Mismo límite, pero SIN el ajuste automático de hilos (comportamiento original
# de PyTorch). Sirve para ver el efecto del ajuste en la tabla comparativa.
medir_docker edge_1cpu_1gb_sin_ajuste --cpus=1 --memory=1g --memory-swap=1g -e PIPELINE_HILOS=torch

# ----------------------------------------------------------------------------
paso "6. Tabla comparativa"
python3 src/comparar_rendimiento.py "$EVID/rendimiento"

paso "Listo"
echo "Toda la evidencia está en: $EVID/"
echo "  registro_completo.txt   lo que viste en pantalla"
echo "  capas_de_la_imagen.txt  cómo quedó construida la imagen"
echo "  salidas/                JSON, imagen y video anotados generados por el contenedor"
echo "  rendimiento/            un JSON por entorno + comparacion.md"
echo
echo "Comprime esa carpeta (sin el video si pesa mucho) y compártela para el reporte."
