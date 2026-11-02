from transformers import AutoTokenizer

"""
Mental model: text -> tokenizer(text) -> token IDs -> model
"""
# Model ID
model_id = "Qwen/Qwen2.5-3B-Instruct"
# Load in the tokenizer for model ID
tokenizer = AutoTokenizer.from_pretrained(model_id)
#print(type(tokenizer))