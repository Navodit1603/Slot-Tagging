import torch
from torch.utils.data import Dataset
from torch.nn.utils.rnn import pad_sequence

class SlotDataset(Dataset):
    '''
        Args:
            sentences: List of sentences, where each sentence is a list of words
            labels: List of tag sequences parallel to sentences
            word2id: Dictionary mapping words to integer IDs
            tag2id: Dictionary mapping tags to integer IDs
    '''
    
    def __init__(self, sentences, labels, word2id, tag2id):
        self.sentences = sentences
        self.labels = labels
        self.word2id = word2id
        self.tag2id = tag2id
    
    def __len__(self):
        return len(self.sentences)
    
    def __getitem__(self, idx):
        # Get a single sample (sentence and its tags) converted to tensors.
        words = self.sentences[idx]
        tags = self.labels[idx]
        
        word_ids = [self.word2id.get(w, self.word2id["<UNK>"]) for w in words]
        tag_ids = [self.tag2id[t] for t in tags]

        return torch.tensor(word_ids), torch.tensor(tag_ids)

def collate_fn(batch):

    # Handles variable-length sequences by padding them to the same length. 
    # This is necessary because PyTorch requires all tensors in a batch to have the same shape.

    words, tags = zip(*batch)
    
    # Pad sequences
    words_padded = pad_sequence(words, batch_first=True, padding_value=0)
    tags_padded = pad_sequence(tags, batch_first=True, padding_value=0)
    
    # Create mask (1 for real tokens, 0 for padding)
    mask = words_padded != 0
    
    return words_padded, tags_padded, mask