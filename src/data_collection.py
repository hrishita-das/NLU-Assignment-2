import pdfplumber
import os

# Define paths
raw_dir = 'data/raw/'
processed_dir = 'data/processed/'
output_file = os.path.join(processed_dir, 'corpus.txt')

# The names you just set in Step 1
pdf_files = ['annual_report.pdf', 'newsletter.pdf', 'pg_regulations.pdf']

def run_collection():
    # Create processed folder if it doesn't exist
    if not os.path.exists(processed_dir):
        os.makedirs(processed_dir)

    full_text = ""
    found_any = False
    
    print("--- Starting Extraction ---")

    for filename in pdf_files:
        file_path = os.path.join(raw_dir, filename)
        
        if os.path.exists(file_path):
            found_any = True
            print(f"Reading: {filename}...")
            try:
                with pdfplumber.open(file_path) as pdf:
                    for page in pdf.pages:
                        page_text = page.extract_text()
                        if page_text:
                            full_text += page_text + "\n"
            except Exception as e:
                print(f"Error reading {filename}: {e}")
        else:
            print(f"Skipping: {filename} (File not found in data/raw/)")

    if found_any and len(full_text.strip()) > 0:
        with open(output_file, 'w', encoding='utf-8') as f:
            f.write(full_text)
        print(f"\nSUCCESS! Text saved to: {output_file}")
        print(f"Total characters extracted: {len(full_text)}")
    else:
        print("\nERROR: No text extracted. Check if files are in data/raw/ and have text.")

if __name__ == "__main__":
    run_collection()