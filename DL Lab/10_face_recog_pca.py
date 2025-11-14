import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_olivetti_faces
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from sklearn.svm import SVC


def eigenfaces_face_recognition():
    # Load the Olivetti faces dataset
    print("Loading face dataset...")
    faces_data = fetch_olivetti_faces(shuffle=True, random_state=42)
    X, y = faces_data.data, faces_data.target

    print(f"Dataset shape: {X.shape}")
    print(f"Number of people: {len(np.unique(y))}")
    print(f"Images per person: {len(y) // len(np.unique(y))}")

    # Split the data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Visualize sample faces
    fig, axes = plt.subplots(2, 5, figsize=(12, 5))
    for i, ax in enumerate(axes.flat):
        ax.imshow(X_train[i].reshape(64, 64), cmap='gray')
        ax.set_title(f'Person {y_train[i]}')
        ax.axis('off')
    plt.suptitle('Sample Training Faces')
    plt.tight_layout()
    plt.show()

    # Apply PCA for dimensionality reduction (Eigenfaces)
    n_components = 100
    pca = PCA(n_components=n_components, whiten=True, random_state=42)

    print(f"Fitting PCA with {n_components} components...")
    X_train_pca = pca.fit_transform(X_train)
    X_test_pca = pca.transform(X_test)

    print(f"Original dimension: {X_train.shape[1]}")
    print(f"Reduced dimension: {X_train_pca.shape[1]}")
    print(f"Explained variance ratio: {pca.explained_variance_ratio_.sum():.3f}")

    # Visualize Eigenfaces
    fig, axes = plt.subplots(2, 5, figsize=(12, 5))
    for i, ax in enumerate(axes.flat):
        ax.imshow(pca.components_[i].reshape(64, 64), cmap='gray')
        ax.set_title(f'Eigenface {i + 1}')
        ax.axis('off')
    plt.suptitle('Top Eigenfaces (Principal Components)')
    plt.tight_layout()
    plt.show()

    # Train a classifier on reduced features
    print("Training SVM classifier...")
    svm_classifier = SVC(kernel='rbf', random_state=42)
    svm_classifier.fit(X_train_pca, y_train)

    # Make predictions
    y_pred = svm_classifier.predict(X_test_pca)

    # Calculate accuracy
    accuracy = accuracy_score(y_test, y_pred)
    print(f"\nFace Recognition Accuracy: {accuracy:.3f}")

    # Visualize reconstruction
    def reconstruct_face(face_vector, pca):
        return pca.inverse_transform(face_vector)

    # Show original vs reconstructed faces
    fig, axes = plt.subplots(3, 4, figsize=(12, 9))
    for i in range(6):
        # Original
        axes[i // 2, (i % 2) * 2].imshow(X_test[i].reshape(64, 64), cmap='gray')
        axes[i // 2, (i % 2) * 2].set_title(f'Original (Person {y_test[i]})')
        axes[i // 2, (i % 2) * 2].axis('off')

        # Reconstructed
        reconstructed = reconstruct_face(X_test_pca[i], pca)
        axes[i // 2, (i % 2) * 2 + 1].imshow(reconstructed.reshape(64, 64), cmap='gray')
        pred_label = y_pred[i]
        true_label = y_test[i]
        color = 'green' if pred_label == true_label else 'red'
        axes[i // 2, (i % 2) * 2 + 1].set_title(f'Reconstructed (Pred: {pred_label})', color=color)
        axes[i // 2, (i % 2) * 2 + 1].axis('off')

    plt.suptitle('Original vs Reconstructed Faces\n(Green=Correct Prediction, Red=Wrong Prediction)')
    plt.tight_layout()
    plt.show()

    # Plot explained variance
    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1)
    plt.plot(np.cumsum(pca.explained_variance_ratio_))
    plt.xlabel('Number of Components')
    plt.ylabel('Cumulative Explained Variance')
    plt.title('PCA Explained Variance')
    plt.grid(True)

    plt.subplot(1, 2, 2)
    plt.bar(range(1, 11), pca.explained_variance_ratio_[:10])
    plt.xlabel('Principal Component')
    plt.ylabel('Explained Variance Ratio')
    plt.title('Top 10 Components Variance')
    plt.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()


# Run face recognition demo
eigenfaces_face_recognition()