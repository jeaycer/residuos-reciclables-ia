#!/usr/bin/env bash
# =============================================================================
#  instalar_nativo.sh — Instalación SIN Docker (entorno virtual de Python)
#  Visión Inteligente · Unidad 4 · Actividad 4.2
# =============================================================================
#  Crea .venv/ en la carpeta del paquete e instala exactamente lo mismo que el
#  Dockerfile. Úsalo en WSL/Ubuntu desde la carpeta raíz del paquete:
#
#      bash scripts/instalar_nativo.sh
#      source .venv/bin/activate
# =============================================================================
set -euo pipefail                       # detenerse ante el primer error

cd "$(dirname "$0")/.."                 # ir a la raíz del paquete
echo "==> Paquete en: $(pwd)"

if ! command -v python3 >/dev/null; then
  echo "ERROR: no se encontró python3. Instálalo con: sudo apt install python3 python3-venv"; exit 1
fi
python3 -m venv .venv || { echo "ERROR: falta el módulo venv. Instálalo con: sudo apt install python3-venv"; exit 1; }
source .venv/bin/activate
python -m pip install --upgrade pip --quiet

echo "==> 1/3 PyTorch para CPU"
pip install --index-url https://download.pytorch.org/whl/cpu torch==2.15.0 torchvision==0.29.2
echo "==> 2/3 Dependencias del proyecto"
pip install -r requirements.txt
echo "==> 3/3 OpenCV sin interfaz gráfica"
pip uninstall -y opencv-python opencv-python-headless
pip install --no-deps opencv-python-headless==5.0.0.93

echo "==> Verificación"
python src/detectar.py --imagen data/ejemplos/caja_celular.jpg
echo
echo "Listo. Para usarlo en una terminal nueva:  source .venv/bin/activate"
