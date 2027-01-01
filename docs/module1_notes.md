# Module 1: Mathematical Foundations – Linear Algebra (Day 2)

**Intern:** Gururaj Channappa Mortigi  
**Intern ID:** NAI122601026  
**Cohort:** December 2026 (Day 2 of 66)  
**Domain:** Artificial Intelligence & Machine Learning

## 5 Key Takeaways

1. **Scalars, Vectors & Matrices:**  
   Every data point is represented as a vector and an entire dataset as a matrix. Core ML algorithms and neural networks rely on matrix multiplication for forward passes and transformations.

2. **Vector Spaces, Norms & Inner Products:**  
   Inner products (dot products) and L1/L2 norms measure vector magnitude and similarity between embeddings. This directly powers cosine similarity and FAISS `IndexFlatIP` retrieval in my Movie Recommendation Engine.

3. **Singular Value Decomposition (SVD):**  
   SVD decomposes a matrix into three smaller matrices, enabling dimensionality reduction and latent factor discovery. This concept directly underpins the `TruncatedSVD` collaborative filtering baseline built on MovieLens-100K.

4. **Eigenvalues, Eigenvectors & PCA:**  
   Eigenvectors of the covariance matrix identify the principal directions of maximum variance, allowing Principal Component Analysis (PCA) to compress high-dimensional feature spaces efficiently.

5. **Tensors & Deep Learning Operations:**  
   Modern deep learning frameworks like PyTorch extend vectors and matrices into multi-dimensional tensors, enabling parallel GPU computation and automatic differentiation (backpropagation).
