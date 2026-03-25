import os
from gensim.models import Word2Vec

# 1. LOAD DATA
input_path = 'data/processed/corpus.txt'
if not os.path.exists(input_path):
    print("Error: processed corpus not found. Run preprocessing first.")
    exit()

with open(input_path, 'r', encoding='utf-8') as f:
    # Treating the corpus as a single sequence of tokens
    sentences = [f.read().lower().split()]

# 2. EXPERIMENT PARAMETERS 
# Added 300 to meet the specific P1 "300-dimensional embedding vector" requirement
dimensions = [50, 100, 300]      # (i) Embedding dimension 
windows = [2, 5]                 # (ii) Context window size 
negative_samples = [5, 15]       # (iii) Number of negative samples 

def train_and_analyze():
    if not os.path.exists('outputs'):
        os.makedirs('outputs')

    results_table = []
    target_word = "academic" 

    # Iterate through architectures: CBOW (sg=0) and Skip-gram (sg=1) [cite: 22]
    for sg_val in [0, 1]:
        model_type = "CBOW" if sg_val == 0 else "Skip-gram"
        
        for d in dimensions:
            for w in windows:
                for n in negative_samples:
                    # Train Model
                    model = Word2Vec(
                        sentences=sentences,
                        vector_size=d,
                        window=w,
                        negative=n,
                        sg=sg_val,
                        min_count=1,
                        workers=4
                    )
                    
                    # Save Model
                    model_name = f"{model_type}_d{d}_w{w}_n{n}"
                    model.save(f"outputs/{model_name}.model")
                    
                    # Analyze: Get top 3 similar words for the formal results table [cite: 25]
                    try:
                        sims = model.wv.most_similar(target_word, topn=3)
                        sim_str = ", ".join([f"{word}({score:.2f})" for word, score in sims])
                    except KeyError:
                        sim_str = "Word not found"
                    
                    results_table.append([model_type, d, w, n, sim_str])

    # 3. PRINT FORMAL RESULTS TABLE [cite: 24]
    print("\n" + "="*85)
    print(f"{'Model':<12} | {'Dim':<5} | {'Win':<5} | {'Neg':<5} | {'Top 3 Similar to: ' + target_word}")
    print("-" * 85)
    for res in results_table:
        print(f"{res[0]:<12} | {res[1]:<5} | {res[2]:<5} | {res[3]:<5} | {res[4]}")
    print("="*85)

if __name__ == "__main__":
    train_and_analyze()