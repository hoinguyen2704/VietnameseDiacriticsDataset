# 🔄 Encoder-Decoder Transformer Architecture

## 📋 Tổng quan

File `transformer_model.py` đã được cập nhật để implement **Encoder-Decoder Transformer** hoàn chỉnh theo chuẩn "Attention Is All You Need" paper.

## 🏗️ Kiến trúc

### 1. **Encoder**
```python
# Input Embedding + Positional Encoding
src_emb = self.src_embedding(src)  # (batch_size, src_len, embedding_dim)
src_emb = self.positional_encoding(src_emb)

# Transformer Encoder Layers
memory = self.encoder(src_emb)  # (batch_size, src_len, embedding_dim)
```

**Components:**
- **Input Embedding**: Chuyển token IDs thành vectors 256 chiều
- **Positional Encoding**: Thêm thông tin vị trí với sin/cos functions
- **Multi-Head Self-Attention**: 16 attention heads
- **Feed-Forward Networks**: 128 hidden units
- **Residual Connections & Layer Normalization**

### 2. **Decoder**
```python
# Target Embedding + Positional Encoding
tgt_emb = self.tgt_embedding(tgt)  # (batch_size, tgt_len, embedding_dim)
tgt_emb = self.positional_encoding(tgt_emb)

# Transformer Decoder Layers
output = self.decoder(tgt_emb, memory, tgt_mask=tgt_mask)
```

**Components:**
- **Target Embedding**: Chuyển output token IDs thành vectors
- **Positional Encoding**: Tương tự encoder
- **Masked Multi-Head Self-Attention**: Causal mask để không nhìn future tokens
- **Cross-Attention**: Attention với encoder output (memory)
- **Feed-Forward Networks**: Tương tự encoder
- **Residual Connections & Layer Normalization**

### 3. **Cross-Attention Mechanism**
```python
# Decoder sử dụng encoder output làm key và value
output = self.decoder(tgt_emb, memory, tgt_mask=tgt_mask)
```

## 🎯 Training Strategy

### **Teacher Forcing**
```python
# Tạo target input và output cho training
tgt_input = tgt[:, :-1]   # Bỏ token cuối (<eos>)
tgt_output = tgt[:, 1:]   # Bỏ token đầu (<sos>)

# Forward pass
output = self.model(src, tgt_input)  # Encoder-Decoder
```

### **Causal Masking**
```python
def generate_square_subsequent_mask(self, sz):
    """Tạo causal mask cho decoder"""
    mask = (torch.triu(torch.ones(sz, sz)) == 1).transpose(0, 1)
    mask = mask.float().masked_fill(mask == 0, float('-inf'))
    return mask
```

## 🔍 Inference Methods

### 1. **Greedy Decoding**
```python
def predict(self, input_text, max_length=100):
    # Encode input
    memory = self.model.encode(src)
    
    # Auto-regressive generation
    tgt = torch.tensor([[self.output_tokenizer.sos_token]])
    for _ in range(max_length):
        output = self.model.decode(tgt, memory, tgt_mask)
        next_token = output[:, -1:, :].argmax(dim=-1)
        tgt = torch.cat([tgt, next_token], dim=1)
        if next_token.item() == self.output_tokenizer.eos_token:
            break
```

### 2. **Beam Search Decoding**
```python
def predict_beam_search(self, input_text, beam_size=5, max_length=100):
    # Maintain multiple candidate sequences
    beams = [(torch.tensor([[self.output_tokenizer.sos_token]]), 0.0)]
    
    for _ in range(max_length):
        new_beams = []
        for beam_seq, beam_score in beams:
            # Generate top-k candidates
            output = self.model.decode(beam_seq, memory, tgt_mask)
            log_probs = torch.log_softmax(output[:, -1, :], dim=-1)
            top_k_log_probs, top_k_indices = log_probs.topk(beam_size, dim=-1)
            
            # Add new candidates
            for i in range(beam_size):
                next_token = top_k_indices[0, i].unsqueeze(0).unsqueeze(0)
                new_seq = torch.cat([beam_seq, next_token], dim=1)
                new_score = beam_score + top_k_log_probs[0, i].item()
                new_beams.append((new_seq, new_score))
        
        # Select top beam_size sequences
        new_beams.sort(key=lambda x: x[1], reverse=True)
        beams = new_beams[:beam_size]
```

## ⚙️ Configuration

```python
config = {
    'models': {
        'Transformer': {
            'embedding_dim': 256,        # Embedding dimension
            'nhead': 16,                 # Number of attention heads
            'num_encoder_layers': 3,     # Number of encoder layers
            'num_decoder_layers': 3,     # Number of decoder layers
            'dim_feedforward': 128,      # Feed-forward dimension
            'dropout': 0.3,              # Dropout rate
        }
    }
}
```

## 🚀 Ưu điểm của Encoder-Decoder Transformer

### ✅ **So với Encoder-only:**
1. **Sequence-to-Sequence**: Phù hợp cho translation, summarization
2. **Cross-Attention**: Decoder có thể focus vào relevant parts của input
3. **Auto-regressive Generation**: Sinh output token-by-token
4. **Better Control**: Có thể control output length và quality

### ✅ **So với RNN/LSTM:**
1. **Parallel Training**: Không cần sequential processing
2. **Long-range Dependencies**: Self-attention xử lý tốt mối quan hệ dài hạn
3. **No Vanishing Gradients**: Attention mechanism ổn định hơn
4. **Scalability**: Có thể scale với longer sequences

## 📊 Performance Metrics

### **Training Metrics:**
- **Loss**: Cross-entropy loss trên output tokens
- **Accuracy**: Token-level accuracy (không tính padding tokens)
- **Perplexity**: Measure của model uncertainty

### **Inference Metrics:**
- **BLEU Score**: Cho sequence generation quality
- **Character Error Rate (CER)**: Cho diacritic restoration
- **Word Error Rate (WER)**: Cho word-level accuracy

## 🔧 Usage Examples

```python
# Training
transformer_runner = train_transformer_model()

# Inference với greedy decoding
result = transformer_runner.predict("toi yeu tieng viet")

# Inference với beam search
result = transformer_runner.predict_beam_search("toi yeu tieng viet", beam_size=5)
```

## 📈 Expected Improvements

Với Encoder-Decoder architecture, model sẽ có:

1. **Better Context Understanding**: Cross-attention giúp decoder hiểu input tốt hơn
2. **Improved Generation Quality**: Auto-regressive generation tự nhiên hơn
3. **Flexible Output Length**: Có thể sinh output với độ dài khác input
4. **Better Handling of Complex Patterns**: Cross-attention mechanism mạnh mẽ

## 🎯 Next Steps

1. **Hyperparameter Tuning**: Thử nghiệm với different configurations
2. **Advanced Decoding**: Implement nucleus sampling, temperature scaling
3. **Model Ensembling**: Combine multiple models
4. **Evaluation Metrics**: Implement BLEU, METEOR scores
5. **Attention Visualization**: Visualize attention weights 