
#!/usr/bin/env bash
set -euo pipefail

# ==========================================
# TensorRT ONNX -> Engine
# Export FP32 and FP16
# ==========================================

# ONNX 模型路径
ONNX_PATH="${1:-model.onnx}"

# 输出目录
OUTPUT_DIR="${2:-engines}"

# 动态输入的张量名和尺寸，如 images:1x3x640x640。
INPUT_SHAPE="${3:-}"

# TensorRT 工具
TRTEXEC="${TRTEXEC:-trtexec}"

# 检查 ONNX
if [ ! -f "$ONNX_PATH" ]; then
    echo "[ERROR] ONNX model not found: $ONNX_PATH"
    exit 1
fi

# 检查 trtexec
if ! command -v "$TRTEXEC" &> /dev/null; then
    echo "[ERROR] TensorRT executable not found: $TRTEXEC" >&2
    echo "Add trtexec to PATH or set TRTEXEC to its absolute path." >&2
    exit 1
fi

SHAPE_ARGS=()
if [[ -n "$INPUT_SHAPE" ]]; then
    SHAPE_ARGS=(
        "--minShapes=$INPUT_SHAPE"
        "--optShapes=$INPUT_SHAPE"
        "--maxShapes=$INPUT_SHAPE"
    )
fi

mkdir -p "$OUTPUT_DIR"

MODEL_NAME=$(basename "$ONNX_PATH" .onnx)

echo "======================================"
echo "ONNX: $ONNX_PATH"
echo "Output: $OUTPUT_DIR"
echo "======================================"

# ------------------------------------------
# 1. FP32
# ------------------------------------------
echo ""
echo "[1/2] Exporting FP32 Engine..."

"$TRTEXEC" \
    --onnx="$ONNX_PATH" \
    --saveEngine="$OUTPUT_DIR/${MODEL_NAME}_fp32.engine" \
    "${SHAPE_ARGS[@]}" \
    --noTF32

echo "[OK] FP32 exported."

# ------------------------------------------
# 2. FP16
# ------------------------------------------
echo ""
echo "[2/2] Exporting FP16 Engine..."

"$TRTEXEC" \
    --onnx="$ONNX_PATH" \
    --saveEngine="$OUTPUT_DIR/${MODEL_NAME}_fp16.engine" \
    "${SHAPE_ARGS[@]}" \
    --fp16

echo "[OK] FP16 exported."

echo ""
echo "======================================"
echo "Export completed!"
echo "======================================"

ls -lh "$OUTPUT_DIR"
