# Assignment 3

## To run this code, run this command

```bash
python main.py < train file > < test.csv > < name of output file >
```

example:
```bash
    python main.py train.csv test.csv test_pred.csv
```
---

## Task Overview
The purpose of this assignment is **slot tagging** a user’s prompt related to questions about movies. The goal is to identify and classify named entities within user queries by assigning each word a label that indicates its semantic type, such as movie names, directors, actors, genres, or countries.

For example:

- **Input:** *show me dramas from China*  
- **Tags:** `O O B_genre O B_country`

In this tagging scheme:
- **B-** denotes the beginning of an entity span (e.g., `B_movie`)
- **I-** denotes continuation of an entity span (e.g., `I_movie`)
- **O** denotes tokens outside any entity

Another example:

- **Input:** *who plays nemo in finding nemo*  
- **Tags:** `O O B_char O B_movie I_movie`

Here, *“nemo”* is identified as a character, and *“finding nemo”* is recognized as a movie title spanning multiple tokens.

---

## Model Architecture
To solve this task, I implemented a **Bidirectional LSTM with a Conditional Random Field (BiLSTM-CRF)** architecture, which is well-suited for sequence labeling tasks.

The model begins with an **embedding layer** that converts each word into a dense vector of dimension **150**. These embeddings are learned from scratch during training and capture semantic relationships between words. A **dropout layer** with a rate of **0.3** is applied to the embeddings to reduce overfitting.

The embedded sequences are then passed through a **two-layer bidirectional LSTM** with a total hidden dimension of **400** (200 per direction). The bidirectional structure allows the model to capture both past and future context. For example, when tagging *“plays”* in *“who plays nemo”*, the model can consider both *“who”* before it and *“nemo”* after it.

The LSTM outputs are passed through another dropout layer and then mapped to tag scores. On top of this, a **CRF layer** performs the final predictions. Unlike a softmax classifier that predicts each tag independently, the CRF models dependencies between adjacent tags and learns transition probabilities between tag pairs. During inference, the CRF uses the **Viterbi algorithm** to find the globally optimal tag sequence. This structured prediction approach typically improves F1 scores by **1–3%** compared to models without a CRF layer.

---

## Data Preparation
Before training, the data had to be carefully prepared. I implemented a CSV loader that handles the training and test files differently due to their distinct column structures. All text is converted to lowercase to reduce vocabulary size and improve generalization (e.g., *“Movie”* and *“movie”* are treated as the same token).

A vocabulary is built from the training data, mapping each unique word to an integer ID. Special tokens are reserved for:
- `<PAD>` with ID 0
- `<UNK>` with ID 1

Because sentences have varying lengths, `<PAD>` tokens are used to pad shorter sentences to match the longest sentence in a batch. A boolean mask is also generated to indicate which positions correspond to real tokens versus padding, allowing the model to ignore padded positions during training and inference.

Since no validation set was provided, I split the training data into **90% training** and **10% validation**. The validation set is used to monitor performance and detect overfitting.

---

## Training
The model is trained using the **Adam optimizer** with a learning rate of **0.001**. Training is performed with a **batch size of 16**, which is relatively small but allows for more frequent parameter updates.

For each batch, the forward pass computes the **negative log-likelihood loss** from the CRF layer. This loss measures how well the predicted tag sequence matches the ground truth under the learned emission and transition probabilities. The loss is then backpropagated through the entire network, and the optimizer updates all parameters.

The model is trained for **25 epochs**, allowing it to see the full dataset multiple times and converge to better parameter values. Dropout with a rate of **0.3** acts as a regularization technique by randomly disabling neurons during training to reduce overfitting.

---

## Experiments & Results
Model performance is evaluated using the **F1 score** from the `seqeval` library, which correctly handles BIO-style tagging by treating multi-token entities as single units rather than evaluating tokens independently. This provides a more meaningful measure of the model’s sequence-level performance.

The classification report further breaks down **precision**, **recall**, and **F1 scores** for each entity type, highlighting which slots are easier for the model and which remain challenging.

Initially, my baseline model achieved an F1 score of **0.74**. To improve performance, I experimented with several hyperparameters, including:
- Number of epochs
- Embedding dimension
- Hidden dimension
- Dropout rate
- Batch size
- Number of LSTM layers

The original model used a single LSTM layer, no dropout, and only 10 epochs, resulting in an F1 score of **0.78** on the validation set and **0.74** on the autograder. After adding dropout (0.5) and increasing training to 15 epochs, the validation F1 dropped to **0.72**, indicating underfitting.

Finally, by increasing the number of epochs to **25**, adding a second LSTM layer, and lowering dropout to **0.3**, the model achieved:
- **Validation F1:** **0.88**
- **Test F1:** **0.77**

These results demonstrate that careful tuning of model depth, regularization, and training duration significantly improved performance on the slot tagging task.
