# CSL 7640: NATURAL LANGUAGE UNDERSTANDING - Assignment 2
**Instructor:** Anand Mishra 
**Submitted By:** Hrishita Das (M25CSE014)
**Date:** March 25, 2026 

---

## 1. Project Overview
This repository contains the complete implementation for Assignment 2, focusing on two core NLP domains:
**Problem 1: Semantic Mapping of IIT Jodhpur Data** - Training Word2Vec (CBOW and Skip-gram) models on localized institutional text to analyze domain-specific hierarchies [cite: 1, 180-184].
**Problem 2: Character-Level Name Generation** - Designing and benchmarking Vanilla RNN, Bidirectional LSTM, and Attention-based architectures for synthetic Indian name generation [cite: 2, 216-250].

---

## 2. Project Structure
The repository is organized into a modular directory structure to ensure maintainability and scalability [cite: 77-80]:

```text
NLU_Assignment_Two/
├── data/
│   ├── processed/
│   │   └── corpus.txt          # Cleaned and tokenized IITJ corpus 
│   ├── raw/                    # Source PDF documents (PG_Regulations, etc.)
│   └── TrainingNames.txt       # 1000 LLM-generated Indian names 
├── outputs/                    # Model checkpoints and visualizations
│   ├── CBOW_d100_w5_n15.model  # Trained Word2Vec variants 
│   ├── Skip-gram_d300_...model # High-dimensional SG variant 
│   ├── Vanilla_RNN.pth         # Saved Problem 2 model weights 
│   ├── BLSTM.pth               # Saved Problem 2 model weights 
│   ├── Attention_RNN.pth       # Saved Problem 2 model weights 
│   ├── viz_cbow.png            # CBOW t-SNE clustering 
│   ├── viz_skipgram.png        # Skip-gram t-SNE clustering 
│   └── wordcloud.png           # Frequency visualization 
├── src/                        # Modular source code 
│   ├── data_collection.py      # IITJ web scraping and PDF extraction
│   ├── preprocessing.py        # Tokenization and cleaning pipeline
│   ├── training.py             # Word2Vec training logic
│   ├── sequence_models.py      # RNN/BLSTM/Attention implementations 
│   ├── semantic_analysis.py    # Cosine similarity and analogies
│   └── visualization.py        # t-SNE and WordCloud generation 
├── requirements.txt            # Python dependencies (scikit-learn, nltk, gensim) 
└── README.md                   # Project documentation

How to run:
Step 1: Environment Setup
Activate your virtual environment and install the pinned dependencies:

PowerShell
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
Step 2: Problem 1 - Data Preparation & Embeddings
Execute the pipeline to extract text, preprocess the corpus, and train the Word2Vec models:

PowerShell
# Extract text from PDFs and clean the data
python src/data_collection.py
python src/preprocessing.py

# Train CBOW and Skip-gram models 
python src/training.py

# Generate semantic neighbors, analogies, and t-SNE plots
python src/semantic_analysis.py
python src/visualization.py

Result: Generates data/processed/corpus.txt (52,027 tokens) and saved .model files in outputs/ .

Step 3: Problem 2 - Sequence Model Benchmarking
Execute the character-level generation logic to train and evaluate the RNN variants:

PowerShell
# Benchmarks Vanilla RNN, BLSTM, and Attention RNN
python src/sequence_models.py

Result: Trains models for 20,000 iterations and outputs a benchmarking table including Novelty Rate, Diversity, and Trainable Parameters.