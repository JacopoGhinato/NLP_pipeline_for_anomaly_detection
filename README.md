# Ideological Anomaly Detection on Social Media Texts  
**NLP, Semantic Embeddings, Clustering and Sentiment-Based Classification**

[![Python](https://img.shields.io/badge/Python-3.10+-blue)]
[![NLP](https://img.shields.io/badge/NLP-Transformers-green)]
[![Clustering](https://img.shields.io/badge/ML-Clustering-orange)]
[![Status](https://img.shields.io/badge/Project-Research%20%26%20Production--Ready-success)]

---

## Overview

This project implements a **scalable NLP pipeline for ideological anomaly detection** on large-scale social media data.  
The system focuses on identifying **polarized and ideologically connoted content** (e.g. No-Vax narratives) from Italian Twitter posts using a **hybrid unsupervised + supervised approach**.

The solution is designed to be:
- **Model-agnostic**
- **Scalable to large datasets**
- **Applicable in real-world monitoring and analytics scenarios**

---

## Business Value

This project addresses concrete industry needs such as:

- Detection of **ideological polarization and misinformation**
- Social media **risk monitoring and trend analysis**
- Support for **content moderation**, **public opinion analysis**, and **policy intelligence**
- Experimental comparison of **unsupervised vs supervised NLP approaches**

The architecture allows easy integration into:
- Data analytics platforms
- Monitoring dashboards
- Research and decision-support systems

---

## Problem Statement

Unsupervised clustering of semantic embeddings often produces **geometrically well-separated clusters** that are **semantically incoherent**.  
This project investigates:

- Whether clustering alone is sufficient for ideological detection
- How sentiment-based supervision improves semantic alignment
- The limits of pure embedding-based anomaly detection

---

## Dataset

- **~19,000 Italian tweets**
- Cleaned, normalized, and labeled (`YES` / `NO`)
- `YES` → ideologically critical / No-Vax content  
- `NO` → neutral or non-ideological content

---
## NLP & Embeddings

- **Models**
  - XLM-RoBERTa Base
  - SBERT
  - Experiments with LLaMA, Gemma, DeepSeek (via Ollama)

- **Embedding Strategy**
  - Mean pooling over last hidden states
  - Batch processing for memory efficiency
  - Chunk-based processing for large datasets

---

## Dimensionality Reduction & Visualization

- **PCA**
  - Used to reduce embeddings before clustering
  - Preserves global variance
- **2D Visualization**
  - Used to inspect semantic separability
  - Shows strong overlap between ideological classes

---

## Unsupervised Clustering

Multiple clustering techniques were evaluated:

- KMeans
- Bisecting KMeans
- Agglomerative Clustering
- Spectral Clustering
- DBSCAN (exploratory)

### Evaluation Metrics
- Silhouette Score
- Homogeneity Score
- Completeness Score
---

## Supervised Sentiment-Based Classification

To overcome clustering limitations, a supervised layer was introduced.

- **Model**
  - `nlptown/bert-base-multilingual-uncased-sentiment`
- **Strategy**
  - Original 5-class sentiment → binary mapping
    - Negative sentiment → `YES`
    - Neutral/Positive → `NO`

---

## Final Performance

- **F1 Score:** ~0.72  
- **Accuracy:** ~0.68  

The supervised approach shows **significantly better alignment** with real ideological labels compared to clustering.



## Technologies Used

- Python
- Hugging Face Transformers
- Sentence-Transformers
- Scikit-learn
- PyTorch
- PCA, KMeans, Agglomerative, Spectral Clustering
- Matplotlib
