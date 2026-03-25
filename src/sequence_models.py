import torch
import torch.nn as nn
import random
import os

# ==========================================================
# PART 1: DATA PREPROCESSING
# ==========================================================
DATA_PATH = 'data/TrainingNames.txt'

if not os.path.exists(DATA_PATH):
    print(f"Error: {DATA_PATH} not found. Please run formatter.py first.")
    exit()

with open(DATA_PATH, 'r', encoding='utf-8') as f:
    # Task 0: Load the 1000 generated Indian names
    names = [line.strip() + "." for line in f.readlines()]

chars = sorted(list(set("".join(names))))
vocab_size = len(chars)
char_to_ix = {ch: i for i, ch in enumerate(chars)}
ix_to_char = {i: ch for i, ch in enumerate(chars)}

def nameToTensor(name):
    tensor = torch.zeros(len(name), 1, vocab_size)
    for li, char in enumerate(name):
        tensor[li][0][char_to_ix[char]] = 1
    return tensor

def targetToTensor(name):
    letter_indexes = [char_to_ix[name[i]] for i in range(1, len(name))]
    return torch.LongTensor(letter_indexes)

# ==========================================================
# PART 2: MODEL DEFINITIONS (TASK-1)
# ==========================================================

# 1. Vanilla RNN
class VanillaRNN(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super(VanillaRNN, self).__init__()
        self.hidden_size = hidden_size
        # Task 1 (ii): Parameters include weights for i2h and h2o layers
        self.i2h = nn.Linear(input_size + hidden_size, hidden_size)
        self.h2o = nn.Linear(hidden_size, output_size)
        self.softmax = nn.LogSoftmax(dim=1)

    def forward(self, input_tensor, hidden_tensor):
        combined = torch.cat((input_tensor, hidden_tensor), 1)
        hidden = torch.tanh(self.i2h(combined))
        output = self.h2o(hidden)
        return self.softmax(output), hidden

    def initHidden(self):
        return torch.zeros(1, self.hidden_size)

# 2. Bidirectional LSTM (BLSTM)
class BLSTMModel(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super(BLSTMModel, self).__init__()
        self.hidden_size = hidden_size
        # Processes sequence in two directions
        self.lstm = nn.LSTM(input_size, hidden_size, batch_first=True, bidirectional=True)
        self.fc = nn.Linear(hidden_size * 2, output_size) # Concatenated output
        self.softmax = nn.LogSoftmax(dim=1)

    def forward(self, input_tensor, hidden):
        output, hidden = self.lstm(input_tensor, hidden)
        output = self.fc(output.view(1, -1))
        return self.softmax(output), hidden

    def initHidden(self):
        # Two directions: Forward and Backward
        return (torch.zeros(2, 1, self.hidden_size), torch.zeros(2, 1, self.hidden_size))

# 3. RNN with Basic Attention
class AttentionRNN(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super(AttentionRNN, self).__init__()
        self.hidden_size = hidden_size
        self.rnn = nn.RNN(input_size, hidden_size, batch_first=True)
        # Alignment layer to calculate attention scores
        self.attn = nn.Linear(hidden_size * 2, 1)
        self.fc = nn.Linear(hidden_size * 2, output_size)
        self.softmax = nn.LogSoftmax(dim=1)

    def forward(self, input_tensor, hidden, encoder_outputs):
        rnn_out, hidden = self.rnn(input_tensor, hidden)
        seq_len = encoder_outputs.size(1)
        # Calculate alignment scores across all previous characters
        curr_h = hidden.permute(1, 0, 2).repeat(1, seq_len, 1)
        combined = torch.cat((curr_h, encoder_outputs), dim=2)
        attn_w = torch.softmax(self.attn(combined), dim=1)
        # Context vector as a weighted sum of past states
        context = torch.bmm(attn_w.transpose(1, 2), encoder_outputs)
        output = self.fc(torch.cat((rnn_out, context), dim=2).squeeze(1))
        return self.softmax(output), hidden, rnn_out

    def initHidden(self):
        return torch.zeros(1, 1, self.hidden_size)

# ==========================================================
# PART 3: UTILS FOR PROBLEM 2 REPORTING
# ==========================================================

def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def get_model_size_mb(model):
    path = "temp_size_check.pth"
    torch.save(model.state_dict(), path)
    size = os.path.getsize(path) / (1024 * 1024)
    os.remove(path)
    return size

# ==========================================================
# PART 4: TRAINING & GENERATION
# ==========================================================

def train_step(model, n_tensor, t_tensor, lr=0.005, is_attn=False):
    optimizer = torch.optim.SGD(model.parameters(), lr=lr)
    criterion = nn.NLLLoss()
    hidden = model.initHidden()
    model.zero_grad()
    loss = 0
    e_outputs = torch.zeros(1, 1, model.hidden_size) if is_attn else None

    for i in range(n_tensor.size(0) - 1):
        if is_attn:
            output, hidden, r_out = model(n_tensor[i].unsqueeze(0), hidden, e_outputs)
            e_outputs = torch.cat((e_outputs, r_out), dim=1)
        else:
            inp = n_tensor[i].unsqueeze(0) if isinstance(model, BLSTMModel) else n_tensor[i]
            output, hidden = model(inp, hidden)
        loss += criterion(output, t_tensor[i].unsqueeze(0))
    loss.backward()
    optimizer.step()
    return loss.item() / n_tensor.size(0)

def generate(model, start_char='A', is_attn=False, temp=0.7):
    model.eval()
    with torch.no_grad():
        if start_char not in char_to_ix: return start_char
        inp = nameToTensor(start_char)
        hidden = model.initHidden()
        out_name = start_char
        e_outs = torch.zeros(1, 1, model.hidden_size) if is_attn else None

        for i in range(15):
            if is_attn:
                output, hidden, r_out = model(inp[0].unsqueeze(0), hidden, e_outs)
                e_outs = torch.cat((e_outs, r_out), dim=1)
            else:
                x = inp[0].unsqueeze(0) if isinstance(model, BLSTMModel) else inp[0]
                output, hidden = model(x, hidden)
            
            probs = output.data.view(-1).div(temp).exp()
            top_i = torch.multinomial(probs, 1)[0]
            char = ix_to_char[top_i.item()]
            if char == '.': break
            out_name += char
            inp = nameToTensor(char)
        return out_name

# ==========================================================
# PART 5: MAIN EXECUTION (TASK 1, 2, 3)
# ==========================================================

if __name__ == "__main__":
    # Specify Hyperparameters (Task-1 iii)
    HIDDEN_SIZE = 128
    ITERATIONS = 20000 
    LEARNING_RATE = 0.005

    models = {
        "Vanilla RNN": VanillaRNN(vocab_size, HIDDEN_SIZE, vocab_size),
        "BLSTM": BLSTMModel(vocab_size, HIDDEN_SIZE // 2, vocab_size),
        "Attention RNN": AttentionRNN(vocab_size, HIDDEN_SIZE, vocab_size)
    }

    # Training Loop
    for name, model in models.items():
        print(f"\n" + "="*50)
        print(f"TRAINING: {name}")
        print(f"Hyperparameters: Hidden={HIDDEN_SIZE}, Layers=1, LR={LEARNING_RATE}")
        print("="*50)
        
        is_attn = "Attention" in name
        for i in range(1, ITERATIONS + 1):
            line = random.choice(names)
            loss = train_step(model, nameToTensor(line), targetToTensor(line), lr=LEARNING_RATE, is_attn=is_attn)
            if i % 5000 == 0: print(f"Iter {i} | Avg Loss: {loss:.4f}")
        
        # Save models to outputs/
        os.makedirs('outputs', exist_ok=True)
        torch.save(model.state_dict(), f"outputs/{name.replace(' ', '_')}.pth")

    # Quantitative Evaluation (Task-2)
    print("\n" + "="*85)
    print(f"{'Model':<20} | {'Params':<10} | {'Size (MB)':<10} | {'Novelty (%)':<12} | {'Diversity'}")
    print("-" * 85)

    with open(DATA_PATH, 'r', encoding='utf-8') as f:
        training_set = set(line.strip() for line in f.readlines())
    valid_starts = [c for c in char_to_ix.keys() if c.isupper()]

    for name, model in models.items():
        is_attn = "Attention" in name
        
        # Calculate Novelty and Diversity
        samples_count = 100
        gen_list = [generate(model, random.choice(valid_starts), is_attn=is_attn) for _ in range(samples_count)]
        novelty = (sum(1 for n in gen_list if n not in training_set) / samples_count) * 100
        diversity = len(set(gen_list)) / samples_count
        
        # Model stats for Task-1 (ii)
        params = count_parameters(model)
        size_mb = get_model_size_mb(model)
        
        print(f"{name:<20} | {params:<10,} | {size_mb:<10.4f} | {novelty:<12.2f} | {diversity:<10.2f}")

        # Qualitative Analysis: Generate 10 names for Task-3
        print(f"\n10 Representative Samples for {name}:")
        ten_samples = [generate(model, random.choice(valid_starts), is_attn=is_attn) for _ in range(10)]
        print(", ".join(ten_samples))
        print("-" * 85)