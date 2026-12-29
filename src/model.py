import torch
from transformers import AutoModelForSequenceClassification
from config import MODEL_NAME, DEVICE


class SentimentAnalyzer:
    def __init__(self, model_name=MODEL_NAME):
        # Tải model pre-trained từ Hugging Face Hub
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name)
        self.model.to(DEVICE)   # Đưa model lên GPU/CPU
        self.model.eval()       # Chế độ dự đoán (không huấn luyện)

    def predict(self, inputs):
        # Đưa input_ids, attention_mask lên cùng thiết bị với model
        inputs = {key: value.to(DEVICE) for key, value in inputs.items()}

        # Chạy model, không tính gradient vì chỉ dự đoán
        with torch.no_grad():
            logits = self.model(**inputs).logits

        # Đổi logits thành xác suất
        probs = torch.softmax(logits, dim=-1)

        # Lấy xác suất lớn nhất và vị trí của nó (0 hoặc 1)
        scores, label_ids = torch.max(probs, dim=-1)

        # Đổi số 0/1 thành chữ NEGATIVE/POSITIVE
        labels = [self.model.config.id2label[i.item()] for i in label_ids]

        return labels, scores.tolist()