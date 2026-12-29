# Sentiment Analysis with Hugging Face

Bài tập thực hành **Phân tích cảm xúc (Sentiment Analysis)** sử dụng mô hình pre-trained từ Hugging Face Hub với thư viện `transformers` và `torch`.

---

## Yêu cầu đề bài

1. Cài đặt thư viện Hugging Face `transformers`.
2. Sử dụng một mô hình Sentiment Analysis pre-trained từ Hugging Face Hub.
3. Thực hiện tokenize một câu mẫu (sample sentence).
4. Thực hiện phân tích cảm xúc (sentiment analysis) trên câu mẫu đó.

---

## Phân công nhóm (2 thành viên)

| Thành viên | Vai trò & Nhiệm vụ | File phụ trách |
| :--- | :--- | :--- |
| **Thành viên 1** (`namph1377-sketch`) | Thiết lập môi trường (`venv`), quản lý thư viện phụ thuộc, cấu hình tham số, xây dựng module tokenize câu mẫu và viết tài liệu dự án | `.gitignore`, `requirements.txt`, `README.md`, `src/config.py`, `src/preprocessing.py` |
| **Thành viên 2** *(chưa cập nhật)* | Xây dựng lớp mô hình Sentiment Analysis pre-trained, tích hợp luồng chạy chính và kiểm thử kết quả | `src/model.py`, `src/main.py` |

---

## Cấu trúc thư mục

```text
Practise3_DeepLearning/
├── src/
│   ├── config.py         # [Thành viên 1] Cấu hình model, câu mẫu, MAX_LENGTH, DEVICE
│   ├── preprocessing.py  # [Thành viên 1] Tải tokenizer và tokenize câu mẫu
│   ├── model.py          # [Thành viên 2] Tải model pre-trained và dự đoán cảm xúc
│   └── main.py           # [Thành viên 2] Điểm chạy chính của chương trình
├── .gitignore            # Loại trừ venv/, __pycache__/, file hệ thống...
├── requirements.txt      # Danh sách thư viện và phiên bản (Python 3.15.2)
└── README.md             # Tài liệu hướng dẫn dự án
```

---

## Hướng dẫn cài đặt môi trường (`venv`)

> Môi trường chuẩn được kiểm thử trên **Python 3.15.2** với `transformers==5.27.1` và `torch==2.16.0`.

### 1. Clone repository

```bash
git clone https://github.com/namph1377-sketch/Practise3_DeepLearning.git
cd Practise3_DeepLearning
```

### 2. Tạo môi trường ảo `venv`

```powershell
python -m venv venv
```

### 3. Kích hoạt môi trường ảo

- **Windows (PowerShell):**
  ```powershell
  .\venv\Scripts\Activate.ps1
  ```
  *(Nếu PowerShell báo lỗi chặn script, chạy trước lệnh: `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`)*

- **Windows (Command Prompt / CMD):**
  ```cmd
  venv\Scripts\activate.bat
  ```

- **macOS / Linux:**
  ```bash
  source venv/bin/activate
  ```

### 4. Cài đặt các thư viện cần thiết

```powershell
pip install -r requirements.txt
```

### 5. Kiểm tra cài đặt

```powershell
python -c "import transformers, torch; print('transformers:', transformers.__version__, '| torch:', torch.__version__)"
```

---

## Giao diện kết nối giữa các module (dành cho Thành viên 2)

Thành viên 1 đã hoàn thiện sẵn `src/config.py` và `src/preprocessing.py` với các thành phần sau:

### 1. `src/config.py`
- `MODEL_NAME`: `"distilbert/distilbert-base-uncased-finetuned-sst-2-english"`
- `SAMPLE_SENTENCE`: Câu mẫu dùng để tokenize và phân tích cảm xúc.
- `MAX_LENGTH`: `128`
- `DEVICE`: Tự động chọn `cuda` nếu có GPU, ngược lại dùng `cpu`.

### 2. `src/preprocessing.py`
- `load_tokenizer()`: Khởi tạo và trả về `AutoTokenizer` tương ứng với `MODEL_NAME`.
- `tokenize_texts(tokenizer, sentences)`: Tokenize câu (hoặc danh sách câu) với `return_tensors="pt"`, `padding=True`, `truncation=True`, `max_length=MAX_LENGTH`; trả về dict tensor gồm `input_ids` và `attention_mask`.

### 3. Quy ước triển khai tiếp cho Thành viên 2
- **`src/model.py`**: Xây dựng lớp `SentimentAnalyzer(model_name=MODEL_NAME)` dùng `AutoModelForSequenceClassification`, có phương thức `predict(inputs)` nhận đầu ra từ `tokenize_texts` và trả về `(labels, scores)`.
- **`src/main.py`**: Gọi `load_tokenizer()`, `tokenize_texts(tokenizer, SAMPLE_SENTENCE)` (in kết quả tokenization gồm `tokens`, `input_ids`, `attention_mask`), sau đó gọi `SentimentAnalyzer` để dự đoán và in nhãn cảm xúc + độ tin cậy.

---

## Chạy chương trình

Sau khi hoàn thiện `src/model.py` và `src/main.py`, kích hoạt `venv` và chạy từ thư mục gốc của repo:

```powershell
python src/main.py
```

> **Lưu ý khi làm việc nhóm với Git:** Không commit thư mục `venv/` lên repository. Trước khi push phần code mới, hãy chạy `git pull origin main` để đồng bộ với code hiện tại trên GitHub.
