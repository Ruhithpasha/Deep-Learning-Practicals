import numpy as np
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from collections import defaultdict
import re


class SimpleWord2Vec:
    def __init__(self, vocab_size, embedding_dim, learning_rate=0.01):
        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim
        self.learning_rate = learning_rate

        # Initialize weights
        self.W1 = np.random.randn(vocab_size, embedding_dim) * 0.01
        self.W2 = np.random.randn(embedding_dim, vocab_size) * 0.01

    def softmax(self, x):
        exp_x = np.exp(x - np.max(x))
        return exp_x / np.sum(exp_x)

    def forward(self, x):
        self.h = np.dot(x, self.W1)
        u = np.dot(self.h, self.W2)
        y_hat = self.softmax(u)
        return y_hat

    def backward(self, x, y, y_hat):
        # Calculate gradients
        delta = y_hat - y

        dW2 = np.outer(self.h, delta)
        dW1 = np.outer(x, np.dot(self.W2, delta))

        # Update weights
        self.W1 -= self.learning_rate * dW1
        self.W2 -= self.learning_rate * dW2

    def train(self, training_data, epochs=100):
        losses = []
        for epoch in range(epochs):
            total_loss = 0
            for x, y in training_data:
                y_hat = self.forward(x)
                self.backward(x, y, y_hat)
                loss = -np.log(y_hat[np.argmax(y)])
                total_loss += loss

            losses.append(total_loss / len(training_data))
            if epoch % 20 == 0:
                print(f"Epoch {epoch}, Loss: {losses[-1]:.4f}")

        return losses


def preprocess_text(text):
    """Simple text preprocessing"""
    text = text.lower()
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    words = text.split()
    return words


def create_vocabulary(words):
    """Create vocabulary from words"""
    word_freq = defaultdict(int)
    for word in words:
        word_freq[word] += 1

    # Sort by frequency and take most common words
    sorted_words = sorted(word_freq.items(), key=lambda x: x[1], reverse=True)
    vocab = {word: i for i, (word, _) in enumerate(sorted_words[:50])}  # Limit vocab size
    return vocab


def create_training_data(words, vocab, window_size=2):
    """Create training data for Word2Vec (Skip-gram)"""
    training_data = []
    vocab_size = len(vocab)

    for i, target_word in enumerate(words):
        if target_word not in vocab:
            continue

        # Get context words
        start = max(0, i - window_size)
        end = min(len(words), i + window_size + 1)

        for j in range(start, end):
            if j != i and words[j] in vocab:
                # Create one-hot vectors
                x = np.zeros(vocab_size)
                y = np.zeros(vocab_size)

                x[vocab[target_word]] = 1
                y[vocab[words[j]]] = 1

                training_data.append((x, y))

    return training_data


def word2vec_demo():
    # Sample text
    text = """
    king queen man woman prince princess royal crown throne palace
    france paris london england berlin germany europe country city
    computer science technology data algorithm programming code
    happy joy sad anger emotion feeling love hate friendship
    """
    # 4 categories: Royalty, Geography, Technology, Emotions
    # ore Idea: "A word is known by the company it keeps"

    # Preprocess and create vocabulary
    words = preprocess_text(text)
    vocab = create_vocabulary(words)
    reverse_vocab = {i: word for word, i in vocab.items()}

    print("Vocabulary:", list(vocab.keys()))
    print(f"Vocabulary size: {len(vocab)}")

    # Create training data
    training_data = create_training_data(words, vocab)
    print(f"Training samples: {len(training_data)}")

    # Train Word2Vec model
    model = SimpleWord2Vec(len(vocab), embedding_dim=10, learning_rate=0.1)
    losses = model.train(training_data, epochs=200)

    # Extract word embeddings
    word_vectors = model.W1

    # Visualize using t-SNE
    tsne = TSNE(n_components=2, random_state=42)
    word_vectors_2d = tsne.fit_transform(word_vectors)

    # Plot the embeddings
    plt.figure(figsize=(12, 8))
    for i, word in reverse_vocab.items():
        plt.scatter(word_vectors_2d[i, 0], word_vectors_2d[i, 1])
        plt.annotate(word, (word_vectors_2d[i, 0], word_vectors_2d[i, 1]),
                     textcoords="offset points", xytext=(5, 5), ha='center')

    plt.title('Word2Vec Embeddings Visualization (t-SNE)')
    plt.xlabel('Dimension 1')
    plt.ylabel('Dimension 2')
    plt.grid(True, alpha=0.3)
    plt.show()

    # Plot training loss
    plt.figure(figsize=(10, 4))
    plt.plot(losses)
    plt.title('Word2Vec Training Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.grid(True)
    plt.show()

    # Demonstrate word analogies
    print("\nWord Analogies (approximate):")
    try:
        king_idx = vocab['king']
        man_idx = vocab['man']
        woman_idx = vocab['woman']

        # king - man + woman ≈ queen
        analogy_vector = word_vectors[king_idx] - word_vectors[man_idx] + word_vectors[woman_idx]

        # Find closest word
        similarities = []
        for i, vec in enumerate(word_vectors):
            similarity = np.dot(analogy_vector, vec) / (np.linalg.norm(analogy_vector) * np.linalg.norm(vec))
            similarities.append((i, similarity))

        similarities.sort(key=lambda x: x[1], reverse=True)
        print("king - man + woman ≈", reverse_vocab[similarities[1][0]])  # Skip the first (itself)

    except KeyError:
        print("Required words not in vocabulary for analogy demonstration")


# Run Word2Vec demo
word2vec_demo()