import os
import re
import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from wordcloud import WordCloud
import matplotlib.pyplot as plt
from collections import Counter

# Ensure resources are available
nltk.download('punkt')
nltk.download('punkt_tab')
nltk.download('stopwords')

# Paths
raw_dir = 'data/raw'
input_file = 'data/processed/corpus.txt'
output_image = 'outputs/wordcloud.png'

def run_preprocessing():
    # 1. Initialize variables to avoid "undefined" warnings
    total_docs = 0
    text = ""

    # 2. COUNT DOCUMENTS 
    if os.path.exists(raw_dir):
        pdf_files = [f for f in os.listdir(raw_dir) if f.endswith('.pdf')]
        total_docs = len(pdf_files) 
    
    # 3. LOAD TEXT
    if not os.path.exists(input_file):
        print(f"Error: {input_file} not found. Run data_collection.py first.")
        return

    with open(input_file, 'r', encoding='utf-8') as f:
        text = f.read()

    # --- REFINED PREPROCESSING ---
    # Removal of boilerplate, non-textual content, and lower-casing 
    clean_text = re.sub(r'[^a-zA-Z\s]', ' ', text).lower()

    # Tokenization 
    raw_tokens = word_tokenize(clean_text)

    # Filter tokens: Stopwords and words shorter than 3 characters
    stop_words = set(stopwords.words('english'))
    stop_words.update(['iit', 'jodhpur', 'indian', 'institute', 'technology', 'page', 'cid'])
    
    tokens = [w for w in raw_tokens if w not in stop_words and len(w) > 2]

    # --- STATISTICS & REPORTING ---
    total_tokens = len(tokens) 
    vocabulary_size = len(set(tokens)) 
    
    # P1: Report top-10 words (frequency-wise) as a comma-separated list
    top_10 = Counter(tokens).most_common(10)
    freq_report = ", ".join([f"{word}, {freq}" for word, freq in top_10])

    print(f"\n" + "="*35)
    print(f"TASK-1: DATASET STATISTICS")
    print(f"="*35)
    print(f"Total Documents:   {total_docs}")
    print(f"Total Tokens:      {total_tokens:,}")
    print(f"Vocabulary Size:   {vocabulary_size:,}")
    print(f"\nTOP-10 FREQUENCIES:\n{freq_report}")
    print(f"="*35)

    # Save cleaned tokens back to the processed file for Task 2 
    with open(input_file, 'w', encoding='utf-8') as f:
        f.write(" ".join(tokens))

    # --- WORD CLOUD  ---
    wordcloud = WordCloud(
        width=800, 
        height=400, 
        background_color='white',
        max_words=150
    ).generate(" ".join(tokens))

    if not os.path.exists('outputs'):
        os.makedirs('outputs')
    
    wordcloud.to_file(output_image)
    
    # Visualization plot 
    plt.figure(figsize=(10, 5))
    plt.imshow(wordcloud, interpolation='bilinear')
    plt.axis('off')
    plt.title(f"Most Frequent Words ({total_docs} Documents)")
    plt.show()

if __name__ == "__main__":
    run_preprocessing()