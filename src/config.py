import torch

# Mô hình pre-trained Sentiment Analysis trên Hugging Face Hub
MODEL_NAME = "distilbert/distilbert-base-uncased-finetuned-sst-2-english"

# Câu mẫu để tokenize và phân tích cảm xúc
SAMPLE_SENTENCE = "I really enjoyed this movie, the acting and story were amazing!"

# Cấu hình xử lý văn bản
MAX_LENGTH = 128

# Thiết bị thực thi: GPU nếu có, nếu không thì dùng CPU
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
