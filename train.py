import torch
from torch.optim import Adam
from tqdm import tqdm

def train_model(model, dataloader, lr=1e-3, epochs=5):
    
    optimizer = Adam(model.parameters(), lr=lr)

    # Training loop
    for epoch in range(epochs):
        # Set model to training mode
        model.train()
        total_loss = 0

        # Iterate through batches with progress bar
        for x, y, mask in tqdm(dataloader):
            # x: word IDs (batch_size, seq_len)
            # y: tag IDs (batch_size, seq_len)
            # mask: padding mask (batch_size, seq_len)
            # tqdm provides a progress bar for monitoring training
            
            # Zero out gradients from previous iteration
            optimizer.zero_grad()
            
            # Forward pass: compute loss
            loss = model(x, y, mask)
            
            # Backward pass: compute gradients
            loss.backward()
            
            # Update model parameters using computed gradients
            optimizer.step()
            
            # Accumulate loss for logging
            total_loss += loss.item()

        # Print average loss for this epoch
        print(f"Epoch {epoch+1} loss: {total_loss/len(dataloader):.3f}")

def predict(model, dataloader, id2tag):
    """
    Args:
        model: Trained BiLSTM_CRF model
        dataloader: PyTorch DataLoader containing data to predict
        id2tag: Dictionary mapping tag IDs back to tag strings
        
    Returns:
        List of predicted tag sequences (as strings)
        Example: [['O', 'O', 'B_genre'], ['O', 'O', 'B_char', 'I_char']]
    """
    # Set model to evaluation mode
    model.eval()
    all_preds = []

    # Disable gradient computation for inference (saves memory and speeds up)
    with torch.no_grad():
        for x, _, mask in dataloader:
            # x: word IDs
            # _: we ignore the dummy tags (not used during inference)
            # mask: padding mask
            
            # Get predictions from model
            # When tags=None, model uses Viterbi decoding to find best sequence
            preds = model(x, tags=None, mask=mask)
            
            # preds is a list of lists of tag IDs (one per sample in batch)
            # Convert tag IDs back to tag strings using id2tag mapping
            for seq in preds:
                all_preds.append([id2tag[i] for i in seq])

    return all_preds