import os
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from gensim.models import Word2Vec
import numpy as np

# Ensure output directory exists
os.makedirs('outputs', exist_ok=True)

def visualize_clusters(model_path, title, save_filename, figure_num):
    if not os.path.exists(model_path):
        print(f"Skipping: {model_path} not found.")
        return

    # Load the trained model
    model = Word2Vec.load(model_path)
    
    # Selected words based on Task 3 results and IITJ context
    words = {
        "Academic": ["research", "phd", "faculty", "professor", "associate", "thrust"],
        "Student": ["student", "learning", "scholar", "btech", "mtech", "awardee"],
        "Admin": ["dean", "office", "registration", "semester", "academic", "foundation"]
    }

    all_words = []
    labels = []
    for category, word_list in words.items():
        for w in word_list:
            if w in model.wv:
                all_words.append(w)
                labels.append(category)

    if not all_words:
        print(f"No matching words found for {title}")
        return

    # Extract vectors
    vectors = np.array([model.wv[w] for w in all_words])

    # 1. t-SNE PROJECTION
    # Perplexity is adjusted for small word sets
    tsne = TSNE(n_components=2, perplexity=min(5, len(all_words)-1), random_state=42, init='pca')
    vectors_2d = tsne.fit_transform(vectors)

    # 2. PLOTTING
    plt.figure(figure_num, figsize=(12, 8))
    colors = {'Academic': '#1f77b4', 'Student': '#2ca02c', 'Admin': '#d62728'}
    
    for i, word in enumerate(all_words):
        plt.scatter(vectors_2d[i, 0], vectors_2d[i, 1], c=colors[labels[i]], s=150, edgecolors='black')
        plt.annotate(word, (vectors_2d[i, 0], vectors_2d[i, 1]), xytext=(7, 7), textcoords='offset points', fontsize=10)

    # Create custom legend
    import matplotlib.patches as mpatches
    legend_patches = [mpatches.Patch(color=c, label=l) for l, c in colors.items()]
    plt.legend(handles=legend_patches, title="Categories")

    plt.title(f"{title}\n(Dimensions: {model.vector_size}, Window: {model.window})")
    plt.grid(True, linestyle='--', alpha=0.5)
    
    # Save the visualization
    save_path = os.path.join('outputs', save_filename)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Plot saved to: {save_path}")

if __name__ == "__main__":
    # Task-4: Comparative analysis of 100D models
    
    # 1. Visualize CBOW (Standard 100D)
    visualize_clusters("outputs/CBOW_d100_w5_n15.model", "CBOW Clustering Analysis", "viz_cbow.png", 1)
    
    # 2. Visualize Skip-gram (Standard 100D)
    visualize_clusters("outputs/Skip-gram_d100_w5_n15.model", "Skip-gram Clustering Analysis", "viz_skipgram.png", 2)

    print("\nVisualizations complete. Opening windows...")
    plt.show()