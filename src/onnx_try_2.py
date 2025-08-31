from optimum.exporters.onnx import main_export
from pathlib import Path

# Replace with your local fine-tuned model path or Hugging Face model name
main_export(
    model_name_or_path="ml_models/flan_t5_v2_fine_tuned/checkpoint-6410",
    output=Path("ml_models/t5_onnx"),
    task="text2text-generation",
    opset=14
)
