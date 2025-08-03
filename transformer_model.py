"""
Transformer Model cho Khôi Phục Dấu Tiếng Việt
Vietnamese Diacritic Restoration using Transformer

Tác giả: Transformer Project
Mục đích: Khôi phục dấu tiếng Việt từ văn bản không có dấu
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from tqdm import tqdm
import os
import json
from collections import Counter
from sklearn.model_selection import train_test_split
import math

# ============================================================================
# CONFIGURATION CLASS
# ============================================================================
class Config:
    """
    Lớp cấu hình để quản lý tất cả tham số của model
    Quản lý dataset, model parameters, training settings
    """
    def __init__(self, dictionary):
        for key, value in dictionary.items():
            if isinstance(value, dict):
                self.__dict__[key] = Config(value)
            else:
                self.__dict__[key] = value

    def __getitem__(self, key):
        return self.__dict__[key]

    def __setitem__(self, key, value):
        self.__dict__[key] = Config(value) if isinstance(value, dict) else value

    def __getattr__(self, key):
        return self.__dict__[key]

    def __setattr__(self, key, value):
        self.__dict__[key] = Config(value) if isinstance(value, dict) else value

    def __str__(self):
        return json.dumps(self.to_dict(), indent=4, default=str)

    def to_dict(self):
        result = {}
        for key, value in self.__dict__.items():
            if isinstance(value, Config):
                result[key] = value.to_dict()
            else:
                result[key] = value
        return result

# ============================================================================
# TOKENIZER CLASS
# ============================================================================
class Tokenizer:
    """
    Lớp tokenizer để chuyển đổi từ thành số và ngược lại
    
    Chức năng:
    - Tạo vocabulary từ dữ liệu training
    - Encode: chuyển câu thành sequence of numbers
    - Decode: chuyển sequence of numbers thành câu
    """
    def __init__(self, texts):
        # Đếm tần suất xuất hiện của từng từ
        counter = Counter(word for sentence in texts for word in str(sentence).split())
        
        # Chỉ giữ lại những từ xuất hiện > 2 lần
        vocab = [word for word, count in counter.items() if count > 2]
        
        # Thêm special tokens
        vocab = ['<pad>', '<sos>', '<eos>', '<unk>'] + sorted(vocab)
        
        # Tạo mapping từ <-> số
        self.word2idx = {word: idx for idx, word in enumerate(vocab)}
        self.idx2word = {idx: word for word, idx in self.word2idx.items()}
        
        # Lưu special token IDs
        self.pad_token = self.word2idx['<pad>']
        self.sos_token = self.word2idx['<sos>']
        self.eos_token = self.word2idx['<eos>']
        self.unk_token = self.word2idx['<unk>']
        self.vocab_size = len(self.word2idx)
        
    def encode(self, sentence, add_special_tokens=False, max_len=None):
        """
        Chuyển câu thành sequence of numbers
        
        Args:
            sentence: câu cần encode
            add_special_tokens: có thêm <sos>, <eos> không
            max_len: độ dài tối đa của sequence
        """
        # Chuyển từng từ thành số, nếu không có trong vocab thì dùng <unk>
        tokens = [self.word2idx.get(word, self.unk_token) for word in str(sentence).split()]
        
        if add_special_tokens:
            tokens = [self.sos_token] + tokens + [self.eos_token]
            
        if max_len is not None:
            if len(tokens) < max_len:
                tokens += [self.pad_token] * (max_len - len(tokens))
            else:
                tokens = tokens[:max_len]
        return tokens
    
    def decode(self, token_ids, skip_special_tokens=False):
        """
        Chuyển sequence of numbers thành câu
        
        Args:
            token_ids: sequence of numbers
            skip_special_tokens: có bỏ qua special tokens không
        """
        if not isinstance(token_ids, list):
            token_ids = token_ids.tolist()
            
        words = []
        for idx in token_ids:
            word = self.idx2word.get(idx, '<unk>')
            words.append(word)
            if word == '<eos>':
                break
        return ' '.join(words)

# ============================================================================
# DATASET CLASS
# ============================================================================
class TextDataset(Dataset):
    """
    Lớp dataset để quản lý dữ liệu training
    
    Chức năng:
    - Load dữ liệu từ input và output texts
    - Tokenize và padding
    - Trả về tensor cho training
    """
    def __init__(self, input_texts, output_texts, input_tokenizer, output_tokenizer, max_len):
        self.input_texts = input_texts
        self.output_texts = output_texts
        self.input_tokenizer = input_tokenizer
        self.output_tokenizer = output_tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.input_texts)

    def __getitem__(self, idx):
        input_text = self.input_texts[idx]
        output_text = self.output_texts[idx]
        
        # Encode cả input và output
        input_ids = self.input_tokenizer.encode(input_text, add_special_tokens=True, max_len=self.max_len)
        output_ids = self.output_tokenizer.encode(output_text, add_special_tokens=True, max_len=self.max_len)
        
        # Chuyển thành tensor
        input_ids = torch.tensor(input_ids, dtype=torch.long)
        output_ids = torch.tensor(output_ids, dtype=torch.long)
        
        return input_ids, output_ids

# ============================================================================
# POSITIONAL ENCODING
# ============================================================================
class PositionalEncoding(nn.Module):
    """
    Positional Encoding cho Transformer
    
    Chức năng:
    - Thêm thông tin vị trí vào embeddings
    - Sử dụng sin/cos functions để tạo positional encoding
    - Giúp model hiểu được thứ tự của các tokens
    """
    def __init__(self, config):
        super().__init__()
        d_model = config['models']['Transformer']['embedding_dim']  # 256
        dropout = config['models']['Transformer']['dropout']  # 0.3
        max_len = config['dataset']['max_len']  # 100

        self.dropout = nn.Dropout(p=dropout)

        # Tạo positional encoding matrix
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        
        # Tính div_term cho sin/cos functions
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * 
                           (-math.log(10000.0) / d_model))
        
        # Áp dụng sin cho các vị trí chẵn
        pe[:, 0::2] = torch.sin(position * div_term)
        # Áp dụng cos cho các vị trí lẻ
        pe[:, 1::2] = torch.cos(position * div_term)
        
        pe = pe.unsqueeze(0)  # Thêm batch dimension
        self.register_buffer('pe', pe)

    def forward(self, x):
        """
        Thêm positional encoding vào input embeddings
        
        Args:
            x: input embeddings shape (batch_size, seq_len, d_model)
            
        Returns:
            x + pe: embeddings với positional information
        """
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)

# ============================================================================
# TRANSFORMER ENCODER-DECODER MODEL
# ============================================================================
class Transformer_Model(nn.Module):
    """
    Transformer Encoder-Decoder Model cho khôi phục dấu tiếng Việt
    
    Kiến trúc hoàn chỉnh theo chuẩn "Attention Is All You Need":
    1. Encoder: xử lý input sequence (câu không dấu)
    2. Decoder: sinh output sequence (câu có dấu)
    3. Cross-Attention: kết nối encoder và decoder
    
    Components:
    - Input Embedding + Positional Encoding
    - Encoder: Self-Attention + Feed-Forward
    - Target Embedding + Positional Encoding  
    - Decoder: Self-Attention + Cross-Attention + Feed-Forward
    - Output Projection
    
    Ưu điểm của Encoder-Decoder Transformer:
    - Xử lý tốt sequence-to-sequence tasks
    - Cross-attention mechanism
    - Parallel training với teacher forcing
    - Auto-regressive generation
    """
    def __init__(self, config):
        super().__init__()
        
        # 1. EMBEDDING LAYERS
        # Source embedding (input: câu không dấu)
        self.src_embedding = nn.Embedding(
            config['dataset']['input_vocab_size'],  # 31,045 từ
            config['models']['Transformer']['embedding_dim'],  # 256 chiều
            padding_idx=config['dataset']['input_padding_idx']  # 0
        )
        
        # Target embedding (output: câu có dấu)
        self.tgt_embedding = nn.Embedding(
            config['dataset']['output_vocab_size'],  # 36,192 từ
            config['models']['Transformer']['embedding_dim'],  # 256 chiều
            padding_idx=config['dataset']['output_padding_idx']  # 0
        )
        
        # 2. POSITIONAL ENCODING
        # Thêm thông tin vị trí vào embeddings
        self.positional_encoding = PositionalEncoding(config)

        # 3. TRANSFORMER ENCODER
        # Tạo encoder layer với các tham số
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=config['models']['Transformer']['embedding_dim'],  # 256
            nhead=config['models']['Transformer']['nhead'],  # 16 attention heads
            dim_feedforward=config['models']['Transformer']['dim_feedforward'],  # 128
            dropout=config['models']['Transformer']['dropout'],  # 0.3
            batch_first=True  # batch dimension đầu tiên
        )
        
        # Stack nhiều encoder layers
        self.encoder = nn.TransformerEncoder(
            encoder_layer, 
            num_layers=config['models']['Transformer']['num_encoder_layers']  # 3 layers
        )

        # 4. TRANSFORMER DECODER
        # Tạo decoder layer với các tham số
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=config['models']['Transformer']['embedding_dim'],  # 256
            nhead=config['models']['Transformer']['nhead'],  # 16 attention heads
            dim_feedforward=config['models']['Transformer']['dim_feedforward'],  # 128
            dropout=config['models']['Transformer']['dropout'],  # 0.3
            batch_first=True  # batch dimension đầu tiên
        )
        
        # Stack nhiều decoder layers
        self.decoder = nn.TransformerDecoder(
            decoder_layer,
            num_layers=config['models']['Transformer']['num_decoder_layers']  # 3 layers
        )

        # 5. OUTPUT PROJECTION
        # Dự đoán token tiếp theo (36,192 từ)
        self.output_projection = nn.Linear(
            config['models']['Transformer']['embedding_dim'],  # 256
            config['dataset']['output_vocab_size']  # 36,192
        )

    def generate_square_subsequent_mask(self, sz):
        """
        Tạo causal mask cho decoder (không nhìn thấy future tokens)
        
        Args:
            sz: size của sequence
            
        Returns:
            mask: causal mask shape (sz, sz)
        """
        mask = (torch.triu(torch.ones(sz, sz)) == 1).transpose(0, 1)
        mask = mask.float().masked_fill(mask == 0, float('-inf')).masked_fill(mask == 1, float(0.0))
        return mask

    def forward(self, src, tgt=None, tgt_mask=None):
        """
        Forward pass của Encoder-Decoder Transformer
        
        Args:
            src: input tensor shape (batch_size, src_seq_len) - câu không dấu
            tgt: target tensor shape (batch_size, tgt_seq_len) - câu có dấu (cho training)
            tgt_mask: causal mask cho decoder (cho training)
            
        Returns:
            output: logits shape (batch_size, tgt_seq_len, vocab_size)
        """
        # 1. ENCODER FORWARD PASS
        # Source embedding và positional encoding
        src_emb = self.src_embedding(src)  # (batch_size, src_seq_len, embedding_dim)
        src_emb = self.positional_encoding(src_emb)  # Thêm positional information
        
        # Encoder processing
        memory = self.encoder(src_emb)  # (batch_size, src_seq_len, embedding_dim)
        
        # 2. DECODER FORWARD PASS (nếu có target)
        if tgt is not None:
            # Target embedding và positional encoding
            tgt_emb = self.tgt_embedding(tgt)  # (batch_size, tgt_seq_len, embedding_dim)
            tgt_emb = self.positional_encoding(tgt_emb)  # Thêm positional information
            
            # Tạo causal mask nếu không có
            if tgt_mask is None:
                tgt_len = tgt.size(1)
                tgt_mask = self.generate_square_subsequent_mask(tgt_len).to(tgt.device)
            
            # Decoder processing với cross-attention
            output = self.decoder(tgt_emb, memory, tgt_mask=tgt_mask)  # (batch_size, tgt_seq_len, embedding_dim)
            
            # Output projection
            output = self.output_projection(output)  # (batch_size, tgt_seq_len, vocab_size)
            return output
        
        # 3. INFERENCE MODE (không có target)
        else:
            return memory  # Trả về encoder output cho inference

    def encode(self, src):
        """
        Encode input sequence (cho inference)
        
        Args:
            src: input tensor shape (batch_size, src_seq_len)
            
        Returns:
            memory: encoder output shape (batch_size, src_seq_len, embedding_dim)
        """
        src_emb = self.src_embedding(src)
        src_emb = self.positional_encoding(src_emb)
        memory = self.encoder(src_emb)
        return memory

    def decode(self, tgt, memory, tgt_mask=None):
        """
        Decode target sequence (cho inference)
        
        Args:
            tgt: target tensor shape (batch_size, tgt_seq_len)
            memory: encoder output shape (batch_size, src_seq_len, embedding_dim)
            tgt_mask: causal mask cho decoder
            
        Returns:
            output: logits shape (batch_size, tgt_seq_len, vocab_size)
        """
        tgt_emb = self.tgt_embedding(tgt)
        tgt_emb = self.positional_encoding(tgt_emb)
        
        if tgt_mask is None:
            tgt_len = tgt.size(1)
            tgt_mask = self.generate_square_subsequent_mask(tgt_len).to(tgt.device)
        
        output = self.decoder(tgt_emb, memory, tgt_mask=tgt_mask)
        output = self.output_projection(output)
        return output

# ============================================================================
# TRAINING RUNNER
# ============================================================================
class Runner:
    """
    Lớp quản lý training, validation và prediction
    
    Chức năng:
    - Training và validation loops
    - Checkpoint saving/loading
    - Model evaluation
    - Prediction
    """
    def __init__(self, model_name, config, model, optimizer, criterion, device, input_tokenizer, output_tokenizer):
        self.model_name = model_name 
        self.config = config 
        self.model = model.to(device)
        self.optimizer = optimizer
        self.criterion = criterion
        self.device = device
        self.input_tokenizer = input_tokenizer 
        self.output_tokenizer = output_tokenizer 
        
        # Lưu lịch sử training
        self.history = {'train_loss': [], 'val_loss': [], 'train_acc': [], 'val_acc': []}
        self.best_val_acc = float('-inf')
        
        # Đường dẫn checkpoint
        self.pretrained_path = os.path.join(config['train']['pretrained_path'], self.model_name)
        self.checkpoint_path = os.path.join(config['train']['checkpoint_path'], self.model_name)
        os.makedirs(self.checkpoint_path, exist_ok=True)

    def train_one_epoch(self, train_loader):
        """
        Training một epoch với Encoder-Decoder Transformer
        
        Returns:
            avg_loss: loss trung bình
            acc: accuracy trung bình
        """
        self.model.train()
        running_loss = 0.0
        correct = 0
        total = 0
    
        loop = tqdm(train_loader, desc='Training', leave=False)
        for src, tgt in loop:
            src, tgt = src.to(self.device), tgt.to(self.device)
    
            # Teacher forcing: sử dụng target sequence cho training
            # Tạo target input (shifted by 1) và target output
            tgt_input = tgt[:, :-1]  # Bỏ token cuối
            tgt_output = tgt[:, 1:]  # Bỏ token đầu (<sos>)
    
            # Forward pass với encoder-decoder
            self.optimizer.zero_grad()
            output = self.model(src, tgt_input)  # Encoder-Decoder forward
    
            # Reshape cho loss calculation
            output = output.reshape(-1, output.shape[-1])  # (batch_size * seq_len, vocab_size)
            tgt_output = tgt_output.reshape(-1)  # (batch_size * seq_len)
    
            # Calculate loss
            loss = self.criterion(output, tgt_output)
            loss.backward()
            self.optimizer.step()
    
            running_loss += loss.item()
    
            # Calculate accuracy
            preds = output.argmax(dim=-1)
            mask = tgt_output != self.criterion.ignore_index if hasattr(self.criterion, 'ignore_index') else tgt_output != 0
            correct += (preds[mask] == tgt_output[mask]).sum().item()
            total += mask.sum().item()
    
            current_acc = correct / total if total > 0 else 0
            loop.set_postfix(loss=loss.item(), acc=current_acc)
    
        avg_loss = running_loss / len(train_loader)
        acc = correct / total if total > 0 else 0
        self.history['train_loss'].append(avg_loss)
        self.history['train_acc'].append(acc)
        return avg_loss, acc

    def validate_one_epoch(self, val_loader):
        """
        Validation một epoch với Encoder-Decoder Transformer
        
        Returns:
            avg_loss: loss trung bình
            acc: accuracy trung bình
        """
        self.model.eval()
        running_loss = 0.0
        correct = 0
        total = 0
    
        with torch.no_grad():
            loop = tqdm(val_loader, desc='Validating', leave=False)
            for src, tgt in loop:
                src, tgt = src.to(self.device), tgt.to(self.device)
    
                # Teacher forcing cho validation
                tgt_input = tgt[:, :-1]  # Bỏ token cuối
                tgt_output = tgt[:, 1:]  # Bỏ token đầu (<sos>)
    
                # Forward pass với encoder-decoder
                output = self.model(src, tgt_input)  # Encoder-Decoder forward
    
                # Reshape cho loss calculation
                output = output.reshape(-1, output.shape[-1])
                tgt_output = tgt_output.reshape(-1)
    
                # Calculate loss
                loss = self.criterion(output, tgt_output)
                running_loss += loss.item()
    
                # Calculate accuracy
                preds = output.argmax(dim=-1)
                mask = tgt_output != self.criterion.ignore_index if hasattr(self.criterion, 'ignore_index') else tgt_output != 0
                correct += (preds[mask] == tgt_output[mask]).sum().item()
                total += mask.sum().item()
    
                current_acc = correct / total if total > 0 else 0
                loop.set_postfix(loss=loss.item(), acc=current_acc)
    
        avg_loss = running_loss / len(val_loader)
        acc = correct / total if total > 0 else 0
        self.history['val_loss'].append(avg_loss)
        self.history['val_acc'].append(acc)
        return avg_loss, acc

    def save_checkpoint(self, val_acc, epoch):
        """
        Lưu checkpoint (cả current và best)
        """
        os.makedirs(os.path.dirname(os.path.join(self.checkpoint_path, self.model_name)), exist_ok=True)
        
        # Save current epoch checkpoint
        current_checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'val_acc': val_acc,
            'history': self.history
        }
        torch.save(current_checkpoint, os.path.join(self.checkpoint_path, 'current_checkpoint.pt'))

        # Save best model checkpoint nếu validation accuracy cải thiện
        if val_acc > self.best_val_acc:
            self.best_val_acc = val_acc
            best_checkpoint = {
                'epoch': epoch,
                'model_state_dict': self.model.state_dict(),
                'optimizer_state_dict': self.optimizer.state_dict(),
                'val_acc': val_acc,
                'history': self.history
            }
            torch.save(best_checkpoint, os.path.join(self.checkpoint_path, 'best_checkpoint.pt'))
            print(f'Best checkpoint saved at epoch {epoch+1} with validation accuracy: {val_acc:.4f}')

    def load_checkpoint(self, load_best=False):
        """
        Load checkpoint từ file
        
        Args:
            load_best: có load best checkpoint không
            
        Returns:
            epoch: epoch đã load
        """
        try:
            checkpoint_path = os.path.join(self.pretrained_path, 'best_checkpoint.pt' if load_best else 'current_checkpoint.pt')
            checkpoint = torch.load(checkpoint_path, map_location=self.device, weights_only=True)
            self.model.load_state_dict(checkpoint['model_state_dict'])
            self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            self.best_val_acc = checkpoint['val_acc']
            self.history = checkpoint['history']
            print(f'{"Best" if load_best else "Current"} checkpoint loaded from epoch {checkpoint["epoch"]+1} '
                  f'with validation accuracy: {checkpoint["val_acc"]:.4f}')
            return checkpoint['epoch']
        except FileNotFoundError:
            print(f'No checkpoint found at {checkpoint_path}')
            return -1

    def train_model(self, train_loader, val_loader):
        """
        Training toàn bộ model với early stopping
        """
        num_epochs = self.config['train']['max_epochs']
        patience = self.config['train']['patient']
        start_epoch = 0

        # Resume training nếu có checkpoint
        if self.config['train']['resume']:
            start_epoch = self.load_checkpoint(load_best=False)
            if start_epoch == -1:
                print("Starting training from scratch as no checkpoint was found")
                start_epoch = 0
            else:
                start_epoch += 1
                print(f"Resuming training from epoch {start_epoch+1}")

        patience_counter = 0
        best_val_loss = float('inf')

        for epoch in range(start_epoch, num_epochs):
            train_loss, train_acc = self.train_one_epoch(train_loader)
            val_loss, val_acc = self.validate_one_epoch(val_loader)
            
            print(f'Epoch {epoch+1}/{num_epochs}: '
                  f'Train Loss = {train_loss:.4f}, Train Acc = {train_acc:.4f}, '
                  f'Val Loss = {val_loss:.4f}, Val Acc = {val_acc:.4f}')

            self.save_checkpoint(val_acc, epoch)

            # Early stopping
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
            else:
                patience_counter += 1
                print(f'Patience counter: {patience_counter}/{patience}')
                if patience_counter >= patience:
                    print(f'Early stopping triggered after epoch {epoch+1}')
                    break

    def plot_history(self):
        """
        Vẽ đồ thị loss và accuracy chi tiết
        """
        epochs = range(1, len(self.history['train_loss']) + 1)

        # Tạo figure với 2x2 subplots
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle(f'{self.model_name} Training History', fontsize=16, fontweight='bold')

        # Subplot 1: Training Loss
        axes[0, 0].plot(epochs, self.history['train_loss'], 'b-', linewidth=2, label='Train Loss')
        axes[0, 0].plot(epochs, self.history['val_loss'], 'r-', linewidth=2, label='Validation Loss')
        axes[0, 0].set_xlabel('Epochs')
        axes[0, 0].set_ylabel('Loss')
        axes[0, 0].set_title('Loss Over Time')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # Thêm điểm min loss
        min_train_loss_idx = np.argmin(self.history['train_loss'])
        min_val_loss_idx = np.argmin(self.history['val_loss'])
        axes[0, 0].scatter(min_train_loss_idx + 1, self.history['train_loss'][min_train_loss_idx], 
                           color='blue', s=100, zorder=5, label=f'Min Train Loss: {self.history["train_loss"][min_train_loss_idx]:.4f}')
        axes[0, 0].scatter(min_val_loss_idx + 1, self.history['val_loss'][min_val_loss_idx], 
                           color='red', s=100, zorder=5, label=f'Min Val Loss: {self.history["val_loss"][min_val_loss_idx]:.4f}')

        # Subplot 2: Training Accuracy
        axes[0, 1].plot(epochs, self.history['train_acc'], 'g-', linewidth=2, label='Train Accuracy')
        axes[0, 1].plot(epochs, self.history['val_acc'], 'orange', linewidth=2, label='Validation Accuracy')
        axes[0, 1].set_xlabel('Epochs')
        axes[0, 1].set_ylabel('Accuracy')
        axes[0, 1].set_title('Accuracy Over Time')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
        
        # Thêm điểm max accuracy
        max_train_acc_idx = np.argmax(self.history['train_acc'])
        max_val_acc_idx = np.argmax(self.history['val_acc'])
        axes[0, 1].scatter(max_train_acc_idx + 1, self.history['train_acc'][max_train_acc_idx], 
                           color='green', s=100, zorder=5, label=f'Max Train Acc: {self.history["train_acc"][max_train_acc_idx]:.4f}')
        axes[0, 1].scatter(max_val_acc_idx + 1, self.history['val_acc'][max_val_acc_idx], 
                           color='orange', s=100, zorder=5, label=f'Max Val Acc: {self.history["val_acc"][max_val_acc_idx]:.4f}')

        # Subplot 3: Loss Difference (Overfitting Check)
        loss_diff = [abs(train - val) for train, val in zip(self.history['train_loss'], self.history['val_loss'])]
        axes[1, 0].plot(epochs, loss_diff, 'purple', linewidth=2, label='|Train Loss - Val Loss|')
        axes[1, 0].axhline(y=np.mean(loss_diff), color='red', linestyle='--', alpha=0.7, label=f'Mean Diff: {np.mean(loss_diff):.4f}')
        axes[1, 0].set_xlabel('Epochs')
        axes[1, 0].set_ylabel('Loss Difference')
        axes[1, 0].set_title('Overfitting Check (Loss Difference)')
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)

        # Subplot 4: Accuracy Difference
        acc_diff = [abs(train - val) for train, val in zip(self.history['train_acc'], self.history['val_acc'])]
        axes[1, 1].plot(epochs, acc_diff, 'brown', linewidth=2, label='|Train Acc - Val Acc|')
        axes[1, 1].axhline(y=np.mean(acc_diff), color='red', linestyle='--', alpha=0.7, label=f'Mean Diff: {np.mean(acc_diff):.4f}')
        axes[1, 1].set_xlabel('Epochs')
        axes[1, 1].set_ylabel('Accuracy Difference')
        axes[1, 1].set_title('Overfitting Check (Accuracy Difference)')
        axes[1, 1].legend()
        axes[1, 1].grid(True, alpha=0.3)

        plt.tight_layout()
        plt.show()

    def plot_detailed_metrics(self):
        """
        Vẽ biểu đồ chi tiết về metrics training
        """
        epochs = range(1, len(self.history['train_loss']) + 1)
        
        # Tạo figure với 3x2 subplots
        fig, axes = plt.subplots(3, 2, figsize=(16, 12))
        fig.suptitle(f'{self.model_name} Detailed Training Metrics', fontsize=16, fontweight='bold')

        # Subplot 1: Loss với moving average
        window = min(5, len(epochs) // 4)  # Window size cho moving average
        if window > 1:
            train_loss_ma = np.convolve(self.history['train_loss'], np.ones(window)/window, mode='valid')
            val_loss_ma = np.convolve(self.history['val_loss'], np.ones(window)/window, mode='valid')
            ma_epochs = range(window, len(epochs) + 1)
            
            axes[0, 0].plot(epochs, self.history['train_loss'], 'b-', alpha=0.6, label='Train Loss (Raw)')
            axes[0, 0].plot(epochs, self.history['val_loss'], 'r-', alpha=0.6, label='Val Loss (Raw)')
            axes[0, 0].plot(ma_epochs, train_loss_ma, 'b-', linewidth=2, label=f'Train Loss (MA-{window})')
            axes[0, 0].plot(ma_epochs, val_loss_ma, 'r-', linewidth=2, label=f'Val Loss (MA-{window})')
        else:
            axes[0, 0].plot(epochs, self.history['train_loss'], 'b-', linewidth=2, label='Train Loss')
            axes[0, 0].plot(epochs, self.history['val_loss'], 'r-', linewidth=2, label='Val Loss')
        
        axes[0, 0].set_xlabel('Epochs')
        axes[0, 0].set_ylabel('Loss')
        axes[0, 0].set_title('Loss with Moving Average')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)

        # Subplot 2: Accuracy với moving average
        if window > 1:
            train_acc_ma = np.convolve(self.history['train_acc'], np.ones(window)/window, mode='valid')
            val_acc_ma = np.convolve(self.history['val_acc'], np.ones(window)/window, mode='valid')
            
            axes[0, 1].plot(epochs, self.history['train_acc'], 'g-', alpha=0.6, label='Train Acc (Raw)')
            axes[0, 1].plot(epochs, self.history['val_acc'], 'orange', alpha=0.6, label='Val Acc (Raw)')
            axes[0, 1].plot(ma_epochs, train_acc_ma, 'g-', linewidth=2, label=f'Train Acc (MA-{window})')
            axes[0, 1].plot(ma_epochs, val_acc_ma, 'orange', linewidth=2, label=f'Val Acc (MA-{window})')
        else:
            axes[0, 1].plot(epochs, self.history['train_acc'], 'g-', linewidth=2, label='Train Accuracy')
            axes[0, 1].plot(epochs, self.history['val_acc'], 'orange', linewidth=2, label='Val Accuracy')
        
        axes[0, 1].set_xlabel('Epochs')
        axes[0, 1].set_ylabel('Accuracy')
        axes[0, 1].set_title('Accuracy with Moving Average')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)

        # Subplot 3: Loss Rate of Change
        train_loss_change = np.diff(self.history['train_loss'])
        val_loss_change = np.diff(self.history['val_loss'])
        change_epochs = range(2, len(epochs) + 1)
        
        axes[1, 0].plot(change_epochs, train_loss_change, 'b-', label='Train Loss Change')
        axes[1, 0].plot(change_epochs, val_loss_change, 'r-', label='Val Loss Change')
        axes[1, 0].axhline(y=0, color='black', linestyle='-', alpha=0.3)
        axes[1, 0].set_xlabel('Epochs')
        axes[1, 0].set_ylabel('Loss Change')
        axes[1, 0].set_title('Loss Rate of Change')
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)

        # Subplot 4: Accuracy Rate of Change
        train_acc_change = np.diff(self.history['train_acc'])
        val_acc_change = np.diff(self.history['val_acc'])
        
        axes[1, 1].plot(change_epochs, train_acc_change, 'g-', label='Train Acc Change')
        axes[1, 1].plot(change_epochs, val_acc_change, 'orange', label='Val Acc Change')
        axes[1, 1].axhline(y=0, color='black', linestyle='-', alpha=0.3)
        axes[1, 1].set_xlabel('Epochs')
        axes[1, 1].set_ylabel('Accuracy Change')
        axes[1, 1].set_title('Accuracy Rate of Change')
        axes[1, 1].legend()
        axes[1, 1].grid(True, alpha=0.3)

        # Subplot 5: Training Progress Summary
        final_train_loss = self.history['train_loss'][-1]
        final_val_loss = self.history['val_loss'][-1]
        final_train_acc = self.history['train_acc'][-1]
        final_val_acc = self.history['val_acc'][-1]
        
        metrics = ['Final Train Loss', 'Final Val Loss', 'Final Train Acc', 'Final Val Acc']
        values = [final_train_loss, final_val_loss, final_train_acc, final_val_acc]
        colors = ['blue', 'red', 'green', 'orange']
        
        bars = axes[2, 0].bar(metrics, values, color=colors, alpha=0.7)
        axes[2, 0].set_title('Final Training Metrics')
        axes[2, 0].set_ylabel('Value')
        
        # Thêm giá trị trên bars
        for bar, value in zip(bars, values):
            height = bar.get_height()
            axes[2, 0].text(bar.get_x() + bar.get_width()/2., height + 0.01,
                           f'{value:.4f}', ha='center', va='bottom')

        # Subplot 6: Training Statistics
        stats_data = {
            'Min Train Loss': min(self.history['train_loss']),
            'Min Val Loss': min(self.history['val_loss']),
            'Max Train Acc': max(self.history['train_acc']),
            'Max Val Acc': max(self.history['val_acc']),
            'Avg Train Loss': np.mean(self.history['train_loss']),
            'Avg Val Loss': np.mean(self.history['val_loss'])
        }
        
        stats_names = list(stats_data.keys())
        stats_values = list(stats_data.values())
        stats_colors = ['lightblue', 'lightcoral', 'lightgreen', 'lightyellow', 'lightgray', 'lightpink']
        
        bars = axes[2, 1].bar(stats_names, stats_values, color=stats_colors, alpha=0.7)
        axes[2, 1].set_title('Training Statistics')
        axes[2, 1].set_ylabel('Value')
        axes[2, 1].tick_params(axis='x', rotation=45)
        
        # Thêm giá trị trên bars
        for bar, value in zip(bars, stats_values):
            height = bar.get_height()
            axes[2, 1].text(bar.get_x() + bar.get_width()/2., height + 0.001,
                           f'{value:.4f}', ha='center', va='bottom')

        plt.tight_layout()
        plt.show()

    def plot_training_summary(self):
        """
        Vẽ biểu đồ tổng kết training
        """
        epochs = range(1, len(self.history['train_loss']) + 1)
        
        # Tạo figure với 2x1 subplots
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10))
        fig.suptitle(f'{self.model_name} Training Summary', fontsize=16, fontweight='bold')

        # Subplot 1: Combined Loss and Accuracy
        ax1_twin = ax1.twinx()
        
        # Plot loss trên trục y bên trái
        line1 = ax1.plot(epochs, self.history['train_loss'], 'b-', linewidth=2, label='Train Loss')
        line2 = ax1.plot(epochs, self.history['val_loss'], 'r-', linewidth=2, label='Val Loss')
        ax1.set_xlabel('Epochs')
        ax1.set_ylabel('Loss', color='black')
        ax1.tick_params(axis='y', labelcolor='black')
        
        # Plot accuracy trên trục y bên phải
        line3 = ax1_twin.plot(epochs, self.history['train_acc'], 'g--', linewidth=2, label='Train Acc')
        line4 = ax1_twin.plot(epochs, self.history['val_acc'], 'orange--', linewidth=2, label='Val Acc')
        ax1_twin.set_ylabel('Accuracy', color='black')
        ax1_twin.tick_params(axis='y', labelcolor='black')
        
        # Combine legends
        lines = line1 + line2 + line3 + line4
        labels = [l.get_label() for l in lines]
        ax1.legend(lines, labels, loc='center right')
        ax1.grid(True, alpha=0.3)
        ax1.set_title('Loss and Accuracy Over Time')

        # Subplot 2: Training Progress Heatmap
        # Tạo matrix cho heatmap
        progress_matrix = np.array([
            self.history['train_loss'],
            self.history['val_loss'],
            self.history['train_acc'],
            self.history['val_acc']
        ])
        
        im = ax2.imshow(progress_matrix, aspect='auto', cmap='RdYlBu_r')
        ax2.set_xticks(range(len(epochs)))
        ax2.set_xticklabels(epochs)
        ax2.set_yticks(range(4))
        ax2.set_yticklabels(['Train Loss', 'Val Loss', 'Train Acc', 'Val Acc'])
        ax2.set_xlabel('Epochs')
        ax2.set_title('Training Progress Heatmap')
        
        # Thêm colorbar
        cbar = plt.colorbar(im, ax=ax2)
        cbar.set_label('Value')

        plt.tight_layout()
        plt.show()

    def print_training_summary(self):
        """
        In tổng kết training
        """
        print(f"\n{'='*60}")
        print(f"{self.model_name} TRAINING SUMMARY")
        print(f"{'='*60}")
        
        print(f"\n📊 FINAL METRICS:")
        print(f"   Final Train Loss: {self.history['train_loss'][-1]:.6f}")
        print(f"   Final Val Loss:   {self.history['val_loss'][-1]:.6f}")
        print(f"   Final Train Acc:  {self.history['train_acc'][-1]:.6f}")
        print(f"   Final Val Acc:    {self.history['val_acc'][-1]:.6f}")
        
        print(f"\n🏆 BEST PERFORMANCE:")
        print(f"   Best Train Loss:  {min(self.history['train_loss']):.6f} (Epoch {np.argmin(self.history['train_loss'])+1})")
        print(f"   Best Val Loss:    {min(self.history['val_loss']):.6f} (Epoch {np.argmin(self.history['val_loss'])+1})")
        print(f"   Best Train Acc:   {max(self.history['train_acc']):.6f} (Epoch {np.argmax(self.history['train_acc'])+1})")
        print(f"   Best Val Acc:     {max(self.history['val_acc']):.6f} (Epoch {np.argmax(self.history['val_acc'])+1})")
        
        print(f"\n📈 AVERAGE METRICS:")
        print(f"   Avg Train Loss:   {np.mean(self.history['train_loss']):.6f}")
        print(f"   Avg Val Loss:     {np.mean(self.history['val_loss']):.6f}")
        print(f"   Avg Train Acc:    {np.mean(self.history['train_acc']):.6f}")
        print(f"   Avg Val Acc:      {np.mean(self.history['val_acc']):.6f}")
        
        print(f"\n🔍 OVERFITTING ANALYSIS:")
        loss_diff = abs(self.history['train_loss'][-1] - self.history['val_loss'][-1])
        acc_diff = abs(self.history['train_acc'][-1] - self.history['val_acc'][-1])
        print(f"   Final Loss Diff:  {loss_diff:.6f}")
        print(f"   Final Acc Diff:   {acc_diff:.6f}")
        
        if loss_diff > 0.1:
            print("   ⚠️  Potential overfitting detected!")
        else:
            print("   ✅ Good generalization!")
            
        print(f"\n⏱️  TRAINING INFO:")
        print(f"   Total Epochs:     {len(self.history['train_loss'])}")
        print(f"   Best Val Acc:     {self.best_val_acc:.6f}")
        print(f"{'='*60}\n")

    def plot_performance_analysis(self):
        """
        Vẽ biểu đồ phân tích performance chi tiết
        """
        epochs = range(1, len(self.history['train_loss']) + 1)
        
        # Tạo figure với 2x2 subplots
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle(f'{self.model_name} Performance Analysis', fontsize=16, fontweight='bold')
        
        # Subplot 1: Learning Curves với Confidence Intervals
        train_loss_array = np.array(self.history['train_loss'])
        val_loss_array = np.array(self.history['val_loss'])
        
        # Tính moving average và standard deviation
        window = min(5, len(epochs) // 4)
        if window > 1:
            train_loss_ma = np.convolve(train_loss_array, np.ones(window)/window, mode='valid')
            val_loss_ma = np.convolve(val_loss_array, np.ones(window)/window, mode='valid')
            ma_epochs = range(window, len(epochs) + 1)
            
            axes[0, 0].fill_between(epochs, train_loss_array - np.std(train_loss_array), 
                                   train_loss_array + np.std(train_loss_array), alpha=0.3, color='blue', label='Train Loss ± Std')
            axes[0, 0].fill_between(epochs, val_loss_array - np.std(val_loss_array), 
                                   val_loss_array + np.std(val_loss_array), alpha=0.3, color='red', label='Val Loss ± Std')
            axes[0, 0].plot(ma_epochs, train_loss_ma, 'b-', linewidth=2, label='Train Loss (MA)')
            axes[0, 0].plot(ma_epochs, val_loss_ma, 'r-', linewidth=2, label='Val Loss (MA)')
        else:
            axes[0, 0].plot(epochs, train_loss_array, 'b-', linewidth=2, label='Train Loss')
            axes[0, 0].plot(epochs, val_loss_array, 'r-', linewidth=2, label='Val Loss')
        
        axes[0, 0].set_xlabel('Epochs')
        axes[0, 0].set_ylabel('Loss')
        axes[0, 0].set_title('Learning Curves with Confidence Intervals')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # Subplot 2: Performance Metrics Radar Chart
        # Tính các metrics
        final_train_loss = self.history['train_loss'][-1]
        final_val_loss = self.history['val_loss'][-1]
        final_train_acc = self.history['train_acc'][-1]
        final_val_acc = self.history['val_acc'][-1]
        
        # Normalize metrics cho radar chart (0-1 scale)
        max_loss = max(self.history['train_loss'] + self.history['val_loss'])
        min_loss = min(self.history['train_loss'] + self.history['val_loss'])
        max_acc = max(self.history['train_acc'] + self.history['val_acc'])
        min_acc = min(self.history['train_acc'] + self.history['val_acc'])
        
        # Normalize values
        norm_train_loss = 1 - (final_train_loss - min_loss) / (max_loss - min_loss)
        norm_val_loss = 1 - (final_val_loss - min_loss) / (max_loss - min_loss)
        norm_train_acc = (final_train_acc - min_acc) / (max_acc - min_acc)
        norm_val_acc = (final_val_acc - min_acc) / (max_acc - min_acc)
        
        categories = ['Train Loss', 'Val Loss', 'Train Acc', 'Val Acc']
        values = [norm_train_loss, norm_val_loss, norm_train_acc, norm_val_acc]
        
        # Tạo radar chart
        angles = np.linspace(0, 2 * np.pi, len(categories), endpoint=False).tolist()
        values += values[:1]  # Close the plot
        angles += angles[:1]
        
        ax = axes[0, 1]
        ax.plot(angles, values, 'o-', linewidth=2, label='Performance')
        ax.fill(angles, values, alpha=0.25)
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(categories)
        ax.set_ylim(0, 1)
        ax.set_title('Performance Radar Chart')
        ax.grid(True)
        
        # Subplot 3: Training Efficiency
        # Tính training efficiency (accuracy improvement per epoch)
        acc_improvement = np.diff(self.history['train_acc'])
        val_acc_improvement = np.diff(self.history['val_acc'])
        
        axes[1, 0].plot(range(2, len(epochs) + 1), acc_improvement, 'g-', label='Train Acc Improvement')
        axes[1, 0].plot(range(2, len(epochs) + 1), val_acc_improvement, 'orange', label='Val Acc Improvement')
        axes[1, 0].axhline(y=0, color='black', linestyle='-', alpha=0.3)
        axes[1, 0].set_xlabel('Epochs')
        axes[1, 0].set_ylabel('Accuracy Improvement')
        axes[1, 0].set_title('Training Efficiency')
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)
        
        # Subplot 4: Model Convergence Analysis
        # Tính convergence metrics
        convergence_epoch = np.argmin(np.abs(np.diff(self.history['val_loss'])))
        stable_epoch = np.argmax(self.history['val_acc'])
        
        axes[1, 1].plot(epochs, self.history['val_loss'], 'r-', linewidth=2, label='Val Loss')
        axes[1, 1].plot(epochs, self.history['val_acc'], 'orange', linewidth=2, label='Val Acc')
        axes[1, 1].axvline(x=convergence_epoch + 1, color='blue', linestyle='--', alpha=0.7, 
                           label=f'Convergence: Epoch {convergence_epoch + 1}')
        axes[1, 1].axvline(x=stable_epoch + 1, color='green', linestyle='--', alpha=0.7,
                           label=f'Best Performance: Epoch {stable_epoch + 1}')
        axes[1, 1].set_xlabel('Epochs')
        axes[1, 1].set_ylabel('Value')
        axes[1, 1].set_title('Model Convergence Analysis')
        axes[1, 1].legend()
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()

    def predict(self, input_text, max_length=100):
        """
        Dự đoán dấu cho một câu input sử dụng auto-regressive generation
        
        Args:
            input_text: câu không có dấu
            max_length: độ dài tối đa của output sequence
            
        Returns:
            predicted_text: câu có dấu được dự đoán
        """
        # Input validation
        if not input_text or not input_text.strip():
            return ""
        
        if max_length <= 0:
            max_length = self.config['dataset']['max_len']
        
        self.model.eval()
        with torch.no_grad():
            try:
                # Encode input sequence
                encoded_input = self.input_tokenizer.encode(input_text, add_special_tokens=True, max_len=self.config['dataset']['max_len'])
                src = torch.tensor(encoded_input, dtype=torch.long).unsqueeze(0).to(self.device)
                
                # Encode input với encoder
                memory = self.model.encode(src)  # (1, src_len, embedding_dim)
                
                # Initialize target sequence với <sos> token
                tgt = torch.tensor([[self.output_tokenizer.sos_token]], dtype=torch.long).to(self.device)  # (1, 1)
                
                # Auto-regressive generation
                for _ in range(max_length):
                    # Tạo causal mask cho decoder
                    tgt_mask = self.model.generate_square_subsequent_mask(tgt.size(1)).to(self.device)
                    
                    # Decode current sequence
                    output = self.model.decode(tgt, memory, tgt_mask)  # (1, tgt_len, vocab_size)
                    
                    # Lấy token cuối cùng
                    next_token = output[:, -1:, :].argmax(dim=-1)  # (1, 1)
                    
                    # Thêm token mới vào sequence
                    tgt = torch.cat([tgt, next_token], dim=1)  # (1, tgt_len + 1)
                    
                    # Dừng nếu gặp <eos> token
                    if next_token.item() == self.output_tokenizer.eos_token:
                        break
                
                # Decode output sequence
                predicted_text = self.output_tokenizer.decode(tgt[0].tolist(), skip_special_tokens=True)
                
                return predicted_text
                
            except Exception as e:
                print(f"Error during prediction: {e}")
                return input_text  # Return original text if prediction fails

    def predict_beam_search(self, input_text, beam_size=5, max_length=100):
        """
        Dự đoán dấu sử dụng beam search để có kết quả tốt hơn
        
        Args:
            input_text: câu không có dấu
            beam_size: số lượng beams
            max_length: độ dài tối đa của output sequence
            
        Returns:
            predicted_text: câu có dấu được dự đoán
        """
        self.model.eval()
        with torch.no_grad():
            # Encode input sequence
            encoded_input = self.input_tokenizer.encode(input_text, add_special_tokens=True, max_len=self.config['dataset']['max_len'])
            src = torch.tensor(encoded_input, dtype=torch.long).unsqueeze(0).to(self.device)
            
            # Encode input với encoder
            memory = self.model.encode(src)  # (1, src_len, embedding_dim)
            
            # Initialize beam với <sos> token
            beams = [(torch.tensor([[self.output_tokenizer.sos_token]], dtype=torch.long).to(self.device), 0.0)]  # (sequence, score)
            
            for _ in range(max_length):
                new_beams = []
                
                for beam_seq, beam_score in beams:
                    # Dừng nếu sequence đã kết thúc
                    if beam_seq[0, -1].item() == self.output_tokenizer.eos_token:
                        new_beams.append((beam_seq, beam_score))
                        continue
                    
                    # Tạo causal mask
                    tgt_mask = self.model.generate_square_subsequent_mask(beam_seq.size(1)).to(self.device)
                    
                    # Decode current sequence
                    output = self.model.decode(beam_seq, memory, tgt_mask)  # (1, seq_len, vocab_size)
                    
                    # Lấy logits của token cuối
                    logits = output[:, -1, :]  # (1, vocab_size)
                    log_probs = torch.log_softmax(logits, dim=-1)  # (1, vocab_size)
                    
                    # Lấy top-k tokens
                    top_k_log_probs, top_k_indices = log_probs.topk(beam_size, dim=-1)  # (1, beam_size)
                    
                    for i in range(beam_size):
                        next_token = top_k_indices[0, i].unsqueeze(0).unsqueeze(0)  # (1, 1)
                        new_seq = torch.cat([beam_seq, next_token], dim=1)  # (1, seq_len + 1)
                        new_score = beam_score + top_k_log_probs[0, i].item()
                        new_beams.append((new_seq, new_score))
                
                # Chọn top beam_size sequences
                new_beams.sort(key=lambda x: x[1], reverse=True)
                beams = new_beams[:beam_size]
                
                # Dừng nếu tất cả beams đã kết thúc
                if all(beam[0][0, -1].item() == self.output_tokenizer.eos_token for beam in beams):
                    break
            
            # Lấy sequence có score cao nhất
            best_sequence = beams[0][0]
            predicted_text = self.output_tokenizer.decode(best_sequence[0].tolist(), skip_special_tokens=True)
            
            return predicted_text

# ============================================================================
# CONFIGURATION
# ============================================================================
def get_transformer_config():
    """
    Cấu hình cho Transformer model
    """
    config_dict = {
        'dataset': {
            'meta_file': 'vietnamese_sentences/sentences.csv',
            'max_len': 100, 
            'batch_size': 32,     
            'input_vocab_size': 31045, 
            'output_vocab_size': 36192, 
            'input_padding_idx': 0, 
            'output_padding_idx': 0
        },
        'models': {
            'Transformer': {
                'embedding_dim': 256,
                'nhead': 16,  # 16 attention heads
                'num_encoder_layers': 3,  # 3 encoder layers
                'num_decoder_layers': 3,  # 3 decoder layers
                'dim_feedforward': 128,   # Feed-forward dimension
                'dropout': 0.3, 
            }
        },
        'train': {
            'pretrained_path': 'diacritic-restoration-pytorch-default-v3/Transformer',
            'checkpoint_path': 'checkpoints',  
            'exp_name': 'Transformer', 
            'resume': True, 
            'learning_rate': 0.01, 
            'patient': 5, 
            'max_epochs': 60,    
        },
        'device': torch.device('cuda' if torch.cuda.is_available() else 'cpu'), 
    }
    
    return Config(config_dict)

# ============================================================================
# MAIN TRAINING FUNCTION
# ============================================================================
def train_transformer_model():
    """
    Hàm chính để training Transformer model
    """
    # 1. Load configuration
    config = get_transformer_config()
    print('Transformer Configuration:', config)
    
    # 2. Load dataset
    df = pd.read_csv(config['dataset']['meta_file'])
    df = df.dropna(subset=['sentence_with_diacritics'])
    
    # Print dataset statistics
    print(f"\n📊 DATASET STATISTICS:")
    print(f"   Total sentences: {len(df):,}")
    print(f"   Input column: {df['sentence_without_diacritics'].name}")
    print(f"   Output column: {df['sentence_with_diacritics'].name}")
    
    # Analyze sentence lengths
    input_lengths = df['sentence_without_diacritics'].str.split().str.len()
    output_lengths = df['sentence_with_diacritics'].str.split().str.len()
    
    print(f"   Input length - Min: {input_lengths.min()}, Max: {input_lengths.max()}, Mean: {input_lengths.mean():.1f}")
    print(f"   Output length - Min: {output_lengths.min()}, Max: {output_lengths.max()}, Mean: {output_lengths.mean():.1f}")
    print(f"   Sentences > {config['dataset']['max_len']} tokens: {(input_lengths > config['dataset']['max_len']).sum():,}")
    
    # 3. Create tokenizers
    input_texts = df['sentence_without_diacritics'].tolist()
    output_texts = df['sentence_with_diacritics'].tolist()
    
    input_tokenizer = Tokenizer(input_texts)
    output_tokenizer = Tokenizer(output_texts)
    
    # Update config với vocab sizes thực tế
    config['dataset']['input_vocab_size'] = input_tokenizer.vocab_size
    config['dataset']['output_vocab_size'] = output_tokenizer.vocab_size
    config['dataset']['input_padding_idx'] = input_tokenizer.pad_token
    config['dataset']['output_padding_idx'] = output_tokenizer.pad_token
    
    print(f"\n📚 VOCABULARY ANALYSIS:")
    print(f"   Input vocabulary size: {input_tokenizer.vocab_size:,}")
    print(f"   Output vocabulary size: {output_tokenizer.vocab_size:,}")
    print(f"   Vocabulary difference: {output_tokenizer.vocab_size - input_tokenizer.vocab_size:,} (additional diacritic words)")
    print(f"   Special tokens: <pad>={input_tokenizer.pad_token}, <sos>={input_tokenizer.sos_token}, <eos>={input_tokenizer.eos_token}, <unk>={input_tokenizer.unk_token}")
    
    # 4. Create datasets
    train_inputs, val_inputs, train_outputs, val_outputs = train_test_split(
        input_texts, output_texts, test_size=0.2, random_state=42
    )
    
    print(f"\n📈 TRAINING SETUP:")
    print(f"   Training samples: {len(train_inputs):,}")
    print(f"   Validation samples: {len(val_inputs):,}")
    print(f"   Train/Val ratio: {len(train_inputs)/len(val_inputs):.1f}:1")
    print(f"   Batch size: {config['dataset']['batch_size']}")
    print(f"   Steps per epoch: {len(train_inputs) // config['dataset']['batch_size']:,}")
    
    train_dataset = TextDataset(train_inputs, train_outputs, input_tokenizer, output_tokenizer, 
                               max_len=config['dataset']['max_len'])
    val_dataset = TextDataset(val_inputs, val_outputs, input_tokenizer, output_tokenizer, 
                             max_len=config['dataset']['max_len'])
    
    train_loader = DataLoader(train_dataset, batch_size=config['dataset']['batch_size'], shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=config['dataset']['batch_size'], shuffle=False)
    
    # 5. Create model
    transformer_model = Transformer_Model(config).to(config['device'])
    total_params = sum(p.numel() for p in transformer_model.parameters() if p.requires_grad)
    print(f"\n🤖 MODEL ARCHITECTURE:")
    print(f"   Total parameters: {total_params:,}")
    print(f"   Model size: {total_params * 4 / 1024 / 1024:.1f} MB (float32)")
    print(f"   Encoder layers: {config['models']['Transformer']['num_encoder_layers']}")
    print(f"   Decoder layers: {config['models']['Transformer']['num_decoder_layers']}")
    print(f"   Attention heads: {config['models']['Transformer']['nhead']}")
    print(f"   Embedding dim: {config['models']['Transformer']['embedding_dim']}")
    print(f"   Feed-forward dim: {config['models']['Transformer']['dim_feedforward']}")
    
    # 6. Create optimizer and loss function
    transformer_optimizer = optim.SGD(transformer_model.parameters(), lr=config['train']['learning_rate'], momentum=0.9)
    transformer_criterion = nn.CrossEntropyLoss(ignore_index=config['dataset']['output_padding_idx'])
    
    # 7. Create runner
    transformer_runner = Runner('Transformer', config, transformer_model, transformer_optimizer, transformer_criterion, 
                              config['device'], input_tokenizer, output_tokenizer)
    
    # 8. Train model
    print("Starting Transformer training...")
    transformer_runner.train_model(train_loader, val_loader)
    
    # 9. Plot results và in tổng kết
    print("\n🎯 GENERATING TRAINING VISUALIZATIONS...")
    
    # Plot basic history
    transformer_runner.plot_history()
    
    # Plot detailed metrics
    transformer_runner.plot_detailed_metrics()
    
    # Plot training summary
    transformer_runner.plot_training_summary()
    
    # Print training summary
    transformer_runner.print_training_summary()
    
    return transformer_runner

# ============================================================================
# MODEL COMPARISON
# ============================================================================
def plot_model_comparison(lstm_runner, transformer_runner):
    """
    So sánh hiệu suất giữa LSTM và Transformer
    """
    lstm_epochs = range(1, len(lstm_runner.history['train_loss']) + 1)
    transformer_epochs = range(1, len(transformer_runner.history['train_loss']) + 1)
    
    plt.figure(figsize=(15, 10))
    
    # Subplot 1: Train Loss
    plt.subplot(2, 2, 1)
    plt.plot(lstm_epochs, lstm_runner.history['train_loss'], label='LSTM Train Loss', color='blue')
    plt.plot(transformer_epochs, transformer_runner.history['train_loss'], label='Transformer Train Loss', color='orange')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.title('Training Loss Comparison')
    plt.legend()
    
    # Subplot 2: Train Accuracy
    plt.subplot(2, 2, 2)
    plt.plot(lstm_epochs, lstm_runner.history['train_acc'], label='LSTM Train Acc', color='blue')
    plt.plot(transformer_epochs, transformer_runner.history['train_acc'], label='Transformer Train Acc', color='orange')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy')
    plt.title('Training Accuracy Comparison')
    plt.legend()
    
    # Subplot 3: Validation Loss
    plt.subplot(2, 2, 3)
    plt.plot(lstm_epochs, lstm_runner.history['val_loss'], label='LSTM Val Loss', color='blue')
    plt.plot(transformer_epochs, transformer_runner.history['val_loss'], label='Transformer Val Loss', color='orange')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.title('Validation Loss Comparison')
    plt.legend()
    
    # Subplot 4: Validation Accuracy
    plt.subplot(2, 2, 4)
    plt.plot(lstm_epochs, lstm_runner.history['val_acc'], label='LSTM Val Acc', color='blue')
    plt.plot(transformer_epochs, transformer_runner.history['val_acc'], label='Transformer Val Acc', color='orange')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy')
    plt.title('Validation Accuracy Comparison')
    plt.legend()
    
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    # Training Transformer model
    transformer_runner = train_transformer_model()
    
    # Test prediction with multiple long examples
    test_sentences = [
        "khi toi con la mot dua tre toi thuong duoc me dan di cho vao moi buoi sang som de mua thuc an tuoi ngon ve nau bua com cho ca gia dinh",
        "toi yeu tieng viet vi do la ngon ngu cua to quoc va la cau noi giua qua khu hien tai va tuong lai cua dan toc viet nam",
        "hom nay troi dep qua nhung con chim dang hot tren canh cay va anh nang vang roi xuong san nha tao nen mot khong gian that yen binh",
        "ban co khoe khong toi nghe noi gan day ban rat ban ron voi cong viec nhung van co gang danh thoi gian cho gia dinh va ban be",
        "chung ta di hoc nao vi chi co kien thuc moi giup chung ta dat duoc nhung uoc mo va xay dung mot tuong lai tuoi sang hon"
    ]
    
    print("\n🔍 TESTING ENCODER-DECODER TRANSFORMER PREDICTIONS...")
    for i, test_sentence in enumerate(test_sentences, 1):
        print(f"\n--- Test {i} ---")
        print(f"Input: {test_sentence}")
        
        # Test greedy decoding
        predicted_greedy = transformer_runner.predict(test_sentence)
        print(f"Greedy Output: {predicted_greedy}")
        
        # Test beam search decoding
        predicted_beam = transformer_runner.predict_beam_search(test_sentence, beam_size=5)
        print(f"Beam Search Output: {predicted_beam}")
        print("-" * 60)
    
    # Tạo biểu đồ performance analysis
    print("\n📊 CREATING PERFORMANCE ANALYSIS...")
    transformer_runner.plot_performance_analysis()