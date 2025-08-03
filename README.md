# Vietnamese Diacritic Restoration Models

## Tổng quan

Project này triển khai 2 model khác nhau để khôi phục dấu tiếng Việt từ văn bản không có dấu:

- **LSTM Model**: Sử dụng Long Short-Term Memory networks
- **Transformer Model**: Sử dụng Transformer architecture với self-attention

## Cấu trúc Project

```
transfomer/
├── lstm_model.py              # LSTM model implementation
├── transformer_model.py        # Transformer model implementation
├── README.md                  # Hướng dẫn sử dụng
├── vietnamese_sentences/      # Dataset
│   └── sentences.csv
├── diacritic-restoration-pytorch-default-v3/  # Pre-trained models
│   ├── LSTM/
│   │   ├── best_checkpoint.pt
│   │   └── current_checkpoint.pt
│   └── Transformer/
│       ├── best_checkpoint.pt
│       └── current_checkpoint.pt
└── Train_Full/               # Training data
    ├── Chinh tri Xa hoi/
    ├── Doi song/
    ├── Kinh doanh/
    ├── Phap luat/
    ├── Suc khoe/
    ├── The gioi/
    ├── The thao/
    └── Van hoa/
```

## Các thành phần chính

### 1. Configuration Class (`Config`)
- Quản lý tất cả tham số của model
- Dễ dàng thay đổi cấu hình mà không cần sửa code
- Hỗ trợ nested configuration

### 2. Tokenizer Class
- Chuyển đổi từ thành số và ngược lại
- Tạo vocabulary từ dữ liệu training
- Xử lý special tokens: `<pad>`, `<sos>`, `<eos>`, `<unk>`

### 3. Dataset Class (`TextDataset`)
- Quản lý dữ liệu training
- Tokenize và padding
- Trả về tensor cho training

### 4. Model Architectures

#### LSTM Model
```python
# Kiến trúc LSTM
1. Embedding Layer (256 dimensions)
2. LSTM Layers (2 layers, 128 hidden units)
3. Layer Normalization
4. Residual Connections
5. Output Layer (36,192 classes)
```

#### Transformer Model
```python
# Kiến trúc Transformer
1. Embedding Layer (256 dimensions)
2. Positional Encoding
3. Transformer Encoder (3 layers, 16 attention heads)
4. Output Layer (36,192 classes)
```

### 5. Training Runner
- Quản lý training và validation loops
- Checkpoint saving/loading
- Early stopping
- Model evaluation và prediction

## Cách sử dụng

### 1. Training LSTM Model
```bash
python lstm_model.py
```

### 2. Training Transformer Model
```bash
python transformer_model.py
```

### 3. Sử dụng model đã train
```python
# Load LSTM model
from lstm_model import train_lstm_model
lstm_runner = train_lstm_model()

# Dự đoán
result = lstm_runner.predict("khi toi con la mot dua tre")
print(result)  # Output: "khi tôi còn là một đứa trẻ"
```

## So sánh hiệu suất

| Model | Validation Accuracy | Parameters | Ưu điểm |
|-------|-------------------|------------|---------|
| LSTM | 90.08% | 12.9M | - Nhẹ hơn<br>- Phù hợp câu ngắn<br>- Ít tham số |
| Transformer | 93.26% | 18.2M | - Độ chính xác cao hơn<br>- Xử lý tốt mối quan hệ dài hạn<br>- Self-attention mechanism |

## Cấu hình mặc định

### Dataset Configuration
```python
dataset = {
    'max_len': 100,           # Độ dài tối đa câu
    'batch_size': 32,         # Batch size
    'input_vocab_size': 31045,  # Số từ input
    'output_vocab_size': 36192, # Số từ output
}
```

### LSTM Configuration
```python
LSTM = {
    'embedding_dim': 256,     # Chiều embedding
    'hidden_size': 128,       # Kích thước hidden layer
    'num_layers': 2,          # Số layer LSTM
    'dropout': 0.3,           # Dropout rate
}
```

### Transformer Configuration
```python
Transformer = {
    'embedding_dim': 256,     # Chiều embedding
    'nhead': 16,              # Số attention heads
    'num_encoder_layers': 3,  # Số encoder layers
    'dim_feedforward': 128,   # Chiều feed-forward
    'dropout': 0.3,           # Dropout rate
}
```

### Training Configuration
```python
train = {
    'learning_rate': 0.01,    # Learning rate
    'max_epochs': 60,         # Số epoch tối đa
    'patient': 5,             # Early stopping patience
    'resume': True,           # Resume training
}
```

## Dependencies

```bash
pip install torch torchvision torchaudio
pip install pandas numpy matplotlib
pip install tqdm scikit-learn
```

## Ứng dụng thực tế

1. **Xử lý văn bản tiếng Việt**: Tự động thêm dấu cho văn bản không có dấu
2. **Cải thiện OCR**: Nâng cao chất lượng nhận dạng ký tự tiếng Việt
3. **Hỗ trợ nhập liệu**: Giúp người dùng nhập nhanh hơn với bàn phím không có dấu
4. **Xử lý ngôn ngữ tự nhiên**: Tiền xử lý cho các model NLP tiếng Việt

## Lưu ý

- Model cần GPU để training hiệu quả
- Dataset lớn (~766K câu) nên cần thời gian training
- Có thể fine-tune các hyperparameters để cải thiện hiệu suất
- Checkpoint được lưu tự động để resume training

## Tác giả

Transformer Project - Vietnamese Diacritic Restoration 