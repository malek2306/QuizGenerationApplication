import time

import torch
from optimum.onnxruntime import ORTModelForSeq2SeqLM
from transformers import AutoTokenizer

onnx_model_path = "ml_models/t5_onnx"

# Load ONNX model and tokenizer
model = ORTModelForSeq2SeqLM.from_pretrained(onnx_model_path, use_cache=False)
tokenizer = AutoTokenizer.from_pretrained(onnx_model_path)

# Example inference
print("calculating time for inference")

start = time.time()
inputs = tokenizer("Generate a quiz question with multiple choices and an explanation for the topic: java}", return_tensors="pt")
with torch.no_grad():
    outputs = model.generate(**inputs , use_cache=False, max_length=256)
print(tokenizer.decode(outputs[0], skip_special_tokens=True))

print(f"Time taken for inference: {time.time() - start:.2f} seconds")