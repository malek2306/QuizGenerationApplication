import os
from optimum.onnxruntime import ORTModelForSeq2SeqLM

def convert_model():
    """
    Converts the fine-tuned T5 model from a PyTorch checkpoint to ONNX format.
    """
    pytorch_checkpoint_path = "../ml_models/flan_t5_v2_fine_tuned/checkpoint-6410"
    onnx_output_path = "../models/flan_t5_onnx"

    if not os.path.exists(pytorch_checkpoint_path):
        print(f"Error: PyTorch checkpoint not found at '{pytorch_checkpoint_path}'")
        return

    print(f"Loading model from '{pytorch_checkpoint_path}'...")
    model = ORTModelForSeq2SeqLM.from_pretrained(
        pytorch_checkpoint_path,
        export=True
    )

    print(f"Saving ONNX model and tokenizer to '{onnx_output_path}'...")
    model.save_pretrained(onnx_output_path)
    print("Conversion to ONNX complete.")


if __name__ == "__main__":
    convert_model()