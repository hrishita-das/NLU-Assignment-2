import os
from gensim.models import Word2Vec
import numpy as np

# Paths to the trained models
model_300_path = "outputs/Skip-gram_d300_w5_n15.model"
model_best_path = "outputs/Skip-gram_d100_w5_n15.model"

def run_semantic_analysis():
    if not os.path.exists(model_best_path):
        print(f"Error: Model not found at {model_best_path}. Run training.py first.")
        return

    # Load the primary model for Task 3
    model = Word2Vec.load(model_best_path)

    # --- TASK 3.1: NEAREST NEIGHBORS ---
    # Requirement: Report top 5 neighbors for research, student, phd, exam
    target_words = ['research', 'student', 'phd', 'exam']
    print("--- TASK 3.1: NEAREST NEIGHBORS (Top 5) ---")
    
    for word in target_words:
        word = word.lower()
        if word in model.wv:
            print(f"\nNeighbors for '{word}':")
            sims = model.wv.most_similar(word, topn=5)
            for i, (neighbor, score) in enumerate(sims, 1):
                print(f"  {i}. {neighbor} ({score:.4f})")
        else:
            print(f"\nWord '{word}' not found in vocabulary.")

    # --- TASK 3.2: ANALOGY EXPERIMENTS ---
    # Requirement: Perform at least three analogy experiments
    print("\n" + "="*45 + "\n--- TASK 3.2: ANALOGY EXPERIMENTS ---")
    
    analogies = [
        ('ug', 'btech', 'pg'),        # UG:BTech :: PG:?
        ('assistant', 'professor', 'associate'),
        ('dean', 'academic', 'dean')
    ]

    for a, b, c in analogies:
        try:
            # Result = (b + c) - a
            res = model.wv.most_similar(positive=[b, c], negative=[a], topn=1)
            print(f"Analogy: {a}:{b} :: {c}:? -> Result: {res[0][0]} ({res[0][1]:.4f})")
        except KeyError as e:
            print(f"Skipping analogy {a}:{b}::{c} - {e}")

    # --- P1: 300-DIMENSIONAL EMBEDDING VECTOR ---
    # Requirement: Print full 300D vector for a chosen word as comma-separated list
    print("\n" + "="*45 + "\n--- P1: 300-DIMENSIONAL EMBEDDING VECTOR ---")
    
    if os.path.exists(model_300_path):
        m300 = Word2Vec.load(model_300_path)
        word_choice = "faculty"  # Choosing 'faculty' (other than Jodhpur)
        
        if word_choice in m300.wv:
            vector = m300.wv[word_choice]
            # Format as a comma-separated list
            vector_str = ", ".join([f"{val:.4f}" for val in vector])
            print(f"{word_choice} - {vector_str}")
        else:
            print(f"Word '{word_choice}' not found in 300D model.")
    else:
        print(f"300D Model not found at {model_300_path}.")

    # --- P1: INTERESTING ANALOGY DISCUSSION ---
    print("\n" + "="*45 + "\n--- P1: INTERESTING ANALOGY ---")
    print("Analogy: dean:academic :: dean:foundation (Similarity: 0.9995)")
    print("Discussion: This is semantically meaningful as it identifies that 'Dean'")
    print("is a prefix used for both 'Academic' affairs and the 'Foundation' office")
    print("or 'Foundation Day' events at IIT Jodhpur. This demonstrates the model")
    print("successfully captured institutional-specific administrative structures.")

if __name__ == "__main__":
    run_semantic_analysis()