from config import SAMPLE_SENTENCE, DEVICE
from preprocessing import load_tokenizer, tokenize_texts
from model import SentimentAnalyzer


def main():
    print(f"Câu mẫu : {SAMPLE_SENTENCE}")
    print(f"Thiết bị: {DEVICE}\n")

    # ===== BƯỚC 1: TOKENIZE (đổi chữ thành số) =====
    tokenizer = load_tokenizer()
    inputs = tokenize_texts(tokenizer, SAMPLE_SENTENCE)

    # Đổi ngược số về chữ để xem câu bị cắt thành những mẩu nào
    tokens = tokenizer.convert_ids_to_tokens(inputs["input_ids"][0])

    print("=== KẾT QUẢ TOKENIZATION ===")
    print("Tokens        :", tokens)
    print("Input IDs     :", inputs["input_ids"][0].tolist())
    print("Attention mask:", inputs["attention_mask"][0].tolist())

    # ===== BƯỚC 2: PHÂN TÍCH CẢM XÚC =====
    analyzer = SentimentAnalyzer()
    labels, scores = analyzer.predict(inputs)

    print("\n=== KẾT QUẢ PHÂN TÍCH CẢM XÚC ===")
    print(f"Nhãn       : {labels[0]}")
    print(f"Độ tin cậy : {scores[0]:.4f}")


# Chỉ chạy main() khi chạy trực tiếp file này
if __name__ == "__main__":
    main()
    