#!/bin/bash
# Compare LoRA vs Base model on up to 5 validation images
set -e
cd "$(dirname "$0")/../.."

DATA_DIR="data/valid"
OUTPUT_DIR="outputs/comparison"
shopt -s nullglob nocaseglob
images=("$DATA_DIR"/*.{jpg,jpeg,png})
if (( ${#images[@]} == 0 )); then
  echo "No validation images found in $DATA_DIR" >&2
  exit 1
fi
images=("${images[@]:0:5}")
mkdir -p "$OUTPUT_DIR"

echo "==============================================================="
echo "Visual Comparison: LoRA vs Base Model (with Ground Truth)"
echo "==============================================================="
echo ""
echo "Generating predictions for ${#images[@]} validation images..."
echo "Output directory: $OUTPUT_DIR/"
echo ""

for img_path in "${images[@]}"; do
  img="${img_path##*/}"
  output_path="$OUTPUT_DIR/comparison_$img"

  echo "Processing: $img"
  python -m expt.legacy.compare_lora_base \
    --image "$img_path" \
    --data-dir "$DATA_DIR" \
    --config configs/full_lora_config.yaml \
    --weights outputs/sam3_lora_full/best_lora_weights.pt \
    --output "$output_path" \
    --threshold 0.5 \
    --resolution 1008

  echo ""
done

echo "==============================================================="
echo "Comparison complete!"
echo "==============================================================="
echo "Check the outputs in: $OUTPUT_DIR/"
echo ""
ls -lh "$OUTPUT_DIR/"

