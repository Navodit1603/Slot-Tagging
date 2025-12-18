import sys
import csv
import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from data_utils import SlotDataset, collate_fn
from model import BiLSTM_CRF
from train import train_model, predict
from seqeval.metrics import f1_score, classification_report
import os
import random
from collections import Counter

# --- Configuration ---
LOWERCASE = True
MIN_WORD_FREQ = 1        # Keep all words
NUM_EPOCHS = 25
EMBEDDING_DIM = 150
HIDDEN_DIM = 400
DROPOUT = 0.3
BATCH_SIZE = 16
NUM_LAYERS = 2

# --- Helper to check if string is an integer (for ID detection) ---
def is_int(s):
    try: 
        int(s)
        return True
    except ValueError:
        return False

def load_csv(filename, lowercase=False):

    ids = []
    sentences = []
    labels = []
    
    with open(filename, 'r', encoding='utf-8') as f:
        reader = csv.reader(f)
        for i, row in enumerate(reader):
            if not row: continue
            
            # Skip header if recognized
            if row[0].lower() in ["id", "text", "sentence"]:
                continue
                
            words = []
            tags = []
            current_id = str(i) # Default ID if none found
            
            # CASE 1: 3 or more Columns (ID, Text, Tags)
            if len(row) >= 3:
                current_id = row[0]
                text = row[1]
                tag_str = row[2]
                words = text.split()
                tags = tag_str.split()

            # CASE 2: 2 Columns
            elif len(row) == 2:
                # If first column is ID (integer), assume (ID, Text) -> Test Set
                if is_int(row[0]):
                    current_id = row[0]
                    text = row[1]
                    words = text.split()
                    tags = ["O"] * len(words) # Dummy tags
                else:
                    # Assume (Text, Tags)
                    text = row[0]
                    tag_str = row[1]
                    words = text.split()
                    tags = tag_str.split()
            
            # CASE 3: 1 Column (Just text)
            elif len(row) == 1:
                text = row[0]
                words = text.split()
                tags = ["O"] * len(words)

            # Consistency Check
            if len(words) != len(tags):
                if len(tags) == 0:
                    tags = ["O"] * len(words)
                else:
                    min_len = min(len(words), len(tags))
                    words = words[:min_len]
                    tags = tags[:min_len]

            if len(words) > 0:
                if lowercase:
                    words = [w.lower() for w in words]
                sentences.append(words)
                labels.append(tags)
                ids.append(current_id)

    return ids, sentences, labels

if __name__ == "__main__":
    if len(sys.argv) < 4:
        print("Usage: python main.py train.csv test.csv test_pred.csv")
        sys.exit(1)

    train_file = sys.argv[1]
    test_file = sys.argv[2]
    pred_file = sys.argv[3]
    
    print("Loading Data...")
    # Ignore IDs for training data
    _, all_train_sents, all_train_tags = load_csv(train_file, lowercase=LOWERCASE)
    # Capture IDs for test data
    test_ids, test_sents, _ = load_csv(test_file, lowercase=LOWERCASE)
    
    # --- AUTOMATIC VALIDATION SPLIT ---
    print("Splitting training data 90/10 for validation...")
    combined = list(zip(all_train_sents, all_train_tags))
    random.seed(42) 
    random.shuffle(combined)
    all_train_sents, all_train_tags = zip(*combined)
    all_train_sents, all_train_tags = list(all_train_sents), list(all_train_tags)
    
    split_idx = int(len(all_train_sents) * 0.9)
    train_sents = all_train_sents[:split_idx]
    train_tags = all_train_tags[:split_idx]
    val_sents = all_train_sents[split_idx:]
    val_tags = all_train_tags[split_idx:]

    print(f"Training samples: {len(train_sents)}")
    print(f"Validation samples: {len(val_sents)}")

    # build vocabulary wirth word frequencies
    print("Building Vocabulary...")
    word_counts = Counter()
    for s in train_sents:
        word_counts.update(s)
    
    # Only keep words that appear at least MIN_WORD_FREQ times
    word2id = {"<PAD>": 0, "<UNK>": 1}
    for w, count in word_counts.items():
        if count >= MIN_WORD_FREQ:
            word2id[w] = len(word2id)
            
    print(f"Vocabulary Size: {len(word2id)} (Pruned words < {MIN_WORD_FREQ})")

    # Build Tag Set
    tag_set = {t for ts in train_tags + val_tags for t in ts}
    tag2id = {"O": 0}
    for t in tag_set:
        if t != "O":
            tag2id[t] = len(tag2id)
    
    id2tag = {v: k for k, v in tag2id.items()}
    
    # Create Datasets
    train_data = SlotDataset(train_sents, train_tags, word2id, tag2id)
    train_loader = DataLoader(train_data, batch_size=32, shuffle=True, collate_fn=collate_fn)
    
    # Initialize Model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Pass new hyperparameters
    model = BiLSTM_CRF(
        vocab_size=len(word2id), 
        tagset_size=len(tag2id),
        emb_dim=EMBEDDING_DIM,
        hidden_dim=HIDDEN_DIM,
        num_layers=NUM_LAYERS,
        dropout=DROPOUT
    )
    model.to(device)
    
    # Train
    print(f"Training for {NUM_EPOCHS} epochs with {NUM_LAYERS} layers and {DROPOUT} dropout...")
    train_model(model, train_loader, epochs=NUM_EPOCHS)
    
    # --VALIDATION F1 SCORE--
    if len(val_sents) > 0:
        print("\n=== Validation Results ===")
        val_data = SlotDataset(val_sents, val_tags, word2id, tag2id)
        val_loader = DataLoader(val_data, batch_size=32, collate_fn=collate_fn)
        
        val_preds = predict(model, val_loader, id2tag)
        
        f1 = f1_score(val_tags, val_preds)
        print(f"Validation F1 Score: {f1:.4f}")
        print("\nDetailed Classification Report:")
        print(classification_report(val_tags, val_preds))
    
    # --TEST PREDICTIONS--
    print("\nGenerating Test Predictions...")
    test_dummy_tags = [["O"] * len(s) for s in test_sents]
    test_data = SlotDataset(test_sents, test_dummy_tags, word2id, tag2id)
    test_loader = DataLoader(test_data, batch_size=32, shuffle=False, collate_fn=collate_fn)
    
    preds = predict(model, test_loader, id2tag)
    
    # Write to output file with ID,Tags format
    with open(pred_file, "w") as f:
        f.write("ID,IOB Slot tags\n")
        for i, seq in enumerate(preds):
            # Use the captured ID if available, otherwise use index
            current_id = test_ids[i] if i < len(test_ids) else i
            f.write(f"{current_id},{' '.join(seq)}\n")
    
    print(f"Test predictions written to {pred_file}")