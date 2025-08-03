"""
LSTM Model cho Khôi Phục Dấu Tiếng Việt
Vietnamese Diacritic Restoration using LSTM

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
# LSTM MODEL
# ============================================================================
class LSTM_Model(nn.Module):
    """
    LSTM Model cho khôi phục dấu tiếng Việt
    
    Kiến trúc:
    1. Embedding Layer: chuyển token IDs thành vectors
    2. LSTM Layers: xử lý sequence
    3. Layer Normalization: chuẩn hóa
    4. Residual Connections: kết nối tắt
    5. Output Layer: dự đoán token tiếp theo
    """
    def __init__(self, config):
        super().__init__()
        
        # 1. EMBEDDING LAYER
        # Chuyển token IDs thành vectors 256 chiều
        self.embedding = nn.Embedding(
            config['dataset']['input_vocab_size'],  # 31,045 từ
            config['models']['LSTM']['embedding_dim'],  # 256 chiều
            padding_idx=config['dataset']['input_padding_idx']  # 0
        )

        # 2. LSTM LAYERS
        # 2 layers LSTM với 128 hidden units
        self.lstm = nn.LSTM(
            config['models']['LSTM']['embedding_dim'],  # 256
            config['models']['LSTM']['hidden_size'],    # 128
            num_layers=config['models']['LSTM']['num_layers'],  # 2
            batch_first=True,  # batch dimension đầu tiên
            dropout=config['models']['LSTM']['dropout'] if config['models']['LSTM']['num_layers'] > 1 else 0  # 0.3
        )

        # 3. LAYER NORMALIZATION
        # Chuẩn hóa output của từng layer
        self.layer_norms = nn.ModuleList([
            nn.LayerNorm(config['models']['LSTM']['hidden_size']) for _ in range(config['models']['LSTM']['num_layers'])
        ])

        # 4. OUTPUT LAYER
        # Dự đoán token tiếp theo (36,192 từ)
        self.fc = nn.Linear(config['models']['LSTM']['hidden_size'], config['dataset']['output_vocab_size'])

    def forward(self, x):
        """
        Forward pass của model
        
        Args:
            x: input tensor shape (batch_size, seq_len)
            
        Returns:
            output: logits shape (batch_size, seq_len, vocab_size)
        """
        # 1. Embedding
        x = self.embedding(x)  # (batch_size, seq_len, embedding_dim)
        
        # 2. LSTM processing
        out, (h_n, c_n) = self.lstm(x)  # (batch_size, seq_len, hidden_size)

        # 3. Residual connections với layer normalization
        residual = x
        for i in range(len(self.layer_norms)):
            out = self.layer_norms[i](out)
            if residual.shape == out.shape:
                out = out + residual  # Residual connection
            residual = out

        # 4. Output projection
        out = self.fc(out)  # (batch_size, seq_len, vocab_size)
        return out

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
        Training một epoch
        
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
    
            # Forward pass
            self.optimizer.zero_grad()
            output = self.model(src)
    
            # Reshape cho loss calculation
            output = output.reshape(-1, output.shape[-1])  # (batch_size * seq_len, vocab_size)
            tgt = tgt.reshape(-1)  # (batch_size * seq_len)
    
            # Calculate loss
            loss = self.criterion(output, tgt)
            loss.backward()
            self.optimizer.step()
    
            running_loss += loss.item()
    
            # Calculate accuracy
            preds = output.argmax(dim=-1)
            mask = tgt != self.criterion.ignore_index if hasattr(self.criterion, 'ignore_index') else tgt != 0
            correct += (preds[mask] == tgt[mask]).sum().item()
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
        Validation một epoch
        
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
    
                # Forward pass
                output = self.model(src)
    
                # Reshape cho loss calculation
                output = output.reshape(-1, output.shape[-1])
                tgt = tgt.reshape(-1)
    
                # Calculate loss
                loss = self.criterion(output, tgt)
                running_loss += loss.item()
    
                # Calculate accuracy
                preds = output.argmax(dim=-1)
                mask = tgt != self.criterion.ignore_index if hasattr(self.criterion, 'ignore_index') else tgt != 0
                correct += (preds[mask] == tgt[mask]).sum().item()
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
        Vẽ đồ thị loss và accuracy
        """
        epochs = range(1, len(self.history['train_loss']) + 1)

        plt.figure(figsize=(12, 5))

        plt.subplot(1, 2, 1)
        plt.plot(epochs, self.history['train_loss'], label='Train Loss')
        plt.plot(epochs, self.history['val_loss'], label='Val Loss')
        plt.xlabel('Epochs')
        plt.ylabel('Loss')
        plt.title('Loss over Epochs')
        plt.legend()

        plt.subplot(1, 2, 2)
        plt.plot(epochs, self.history['train_acc'], label='Train Acc')
        plt.plot(epochs, self.history['val_acc'], label='Val Acc')
        plt.xlabel('Epochs')
        plt.ylabel('Accuracy')
        plt.title('Accuracy over Epochs')
        plt.legend()

        plt.tight_layout()
        plt.show()

    def predict(self, input_text):
        """
        Dự đoán dấu cho một câu input
        
        Args:
            input_text: câu không có dấu
            
        Returns:
            predicted_text: câu có dấu được dự đoán
        """
        self.model.eval()
        with torch.no_grad():
            # Encode input
            encoded_input = self.input_tokenizer.encode(input_text, add_special_tokens=True, max_len=self.config['dataset']['max_len'])
            tensor = torch.tensor(encoded_input, dtype=torch.long).unsqueeze(0).to(self.device)
        
            # Forward pass
            output = self.model(tensor)
            prediction = output[0].argmax(dim=-1).squeeze(0)

            # Xử lý <unk> tokens
            unk_token_id = self.output_tokenizer.word2idx.get('<unk>')
            prediction_list = prediction.tolist() 
            input_list = encoded_input  
            
            for i in range(len(prediction_list)):
                if prediction_list[i] == unk_token_id:
                    prediction_list[i] = input_list[i]
            
            final_prediction = torch.tensor(prediction_list, dtype=torch.long).to(self.device)
            final_output = self.output_tokenizer.decode(final_prediction)[6:-6]  # Bỏ <sos> và <eos>
            
            return final_output

# ============================================================================
# CONFIGURATION
# ============================================================================
def get_lstm_config():
    """
    Cấu hình cho LSTM model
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
            'LSTM': {
                'embedding_dim': 256, 
                'hidden_size': 128, 
                'num_layers': 2, 
                'dropout': 0.3, 
            }
        },
        'train': {
            'pretrained_path': 'diacritic-restoration-pytorch-default-v3/LSTM', 
            'checkpoint_path': 'checkpoints',  
            'exp_name': 'LSTM', 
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
def train_lstm_model():
    """
    Hàm chính để training LSTM model
    """
    # 1. Load configuration
    config = get_lstm_config()
    print('LSTM Configuration:', config)
    
    # 2. Load dataset
    df = pd.read_csv(config['dataset']['meta_file'])
    df = df.dropna(subset=['sentence_with_diacritics'])
    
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
    
    # 4. Create datasets
    train_inputs, val_inputs, train_outputs, val_outputs = train_test_split(
        input_texts, output_texts, test_size=0.2, random_state=42
    )
    
    train_dataset = TextDataset(train_inputs, train_outputs, input_tokenizer, output_tokenizer, 
                               max_len=config['dataset']['max_len'])
    val_dataset = TextDataset(val_inputs, val_outputs, input_tokenizer, output_tokenizer, 
                             max_len=config['dataset']['max_len'])
    
    train_loader = DataLoader(train_dataset, batch_size=config['dataset']['batch_size'], shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=config['dataset']['batch_size'], shuffle=False)
    
    # 5. Create model
    lstm_model = LSTM_Model(config).to(config['device'])
    print(f"LSTM Model created with {sum(p.numel() for p in lstm_model.parameters() if p.requires_grad)} parameters")
    
    # 6. Create optimizer and loss function
    lstm_optimizer = optim.SGD(lstm_model.parameters(), lr=config['train']['learning_rate'], momentum=0.9)
    lstm_criterion = nn.CrossEntropyLoss(ignore_index=config['dataset']['output_padding_idx'])
    
    # 7. Create runner
    lstm_runner = Runner('LSTM', config, lstm_model, lstm_optimizer, lstm_criterion, 
                        config['device'], input_tokenizer, output_tokenizer)
    
    # 8. Train model
    print("Starting LSTM training...")
    lstm_runner.train_model(train_loader, val_loader)
    
    # 9. Plot results
    lstm_runner.plot_history()
    
    return lstm_runner

if __name__ == "__main__":
    # Training LSTM model
    lstm_runner = train_lstm_model()
    
    # Test prediction
    test_sentence = "khi toi con la mot dua tre"
    predicted = lstm_runner.predict(test_sentence)
    print(f"Input: {test_sentence}")
    print(f"LSTM Output: {predicted}") 