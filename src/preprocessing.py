from transformers import AutoTokenizer
from config import MODEL_NAME, MAX_LENGTH

def load_tokenizer():
    # Khởi tạo tokenizer
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    return tokenizer

def tokenize_texts(tokenizer, sentences):
    inputs = tokenizer(
        sentences,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=MAX_LENGTH
    )

    return inputs
