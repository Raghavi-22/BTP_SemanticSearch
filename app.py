import os
import re
import PyPDF2
import numpy as np
import fitz  # PyMuPDF for PDF editing
from flask import Flask, request, render_template, redirect, url_for, flash
from sentence_transformers import SentenceTransformer
import faiss
from joblib import Parallel, delayed
from textblob import TextBlob  # Import TextBlob for spelling correction
import string
from difflib import SequenceMatcher

app = Flask(__name__)
app.secret_key = 'supersecretkey'  # Required for flash messages
UPLOAD_FOLDER = 'static/uploads'
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# Ensure the upload folder exists
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Load the SentenceTransformer model (CPU only)
model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")


# Global variables to store index, text chunks, and PDF path
index = None
text_chunks = None
pdf_path = None


def parse_pdf(file_path):
    """Extract text from PDF and associate paragraphs with page numbers."""
    paragraphs_with_page_refs = []
    with open(file_path, 'rb') as file:
        reader = PyPDF2.PdfReader(file)
        for page_num, page in enumerate(reader.pages, 1):
            text = page.extract_text()
            if text:
                paragraphs = [p.strip() for p in text.split('\n\n') if p.strip()]
                for para in paragraphs:
                    paragraphs_with_page_refs.append((para, page_num))
    return paragraphs_with_page_refs


def chunk_text_by_paragraphs(paragraphs_with_refs, max_chunk_size=256):
    """Chunk paragraphs into smaller pieces if needed, with page references."""
    chunks = []
    for para, page_num in paragraphs_with_refs:
        words = para.split()
        if len(words) <= max_chunk_size:
            chunks.append((para, [page_num]))
        else:
            start = 0
            while start < len(words):
                end = start + max_chunk_size
                chunk = ' '.join(words[start:end])
                chunks.append((chunk, [page_num]))
                start = end
    return chunks


def get_embeddings_parallel(text_chunks, model, batch_size=64, n_jobs=-1):
    """Generate embeddings for text chunks in parallel on CPU."""
    texts = [chunk[0] for chunk in text_chunks]

    def process_batch(batch):
        return model.encode(batch, convert_to_numpy=True)

    batches = [texts[i:i + batch_size] for i in range(0, len(texts), batch_size)]

    embeddings_list = Parallel(n_jobs=n_jobs, backend="threading")(
        delayed(process_batch)(batch) for batch in batches
    )

    return np.vstack(embeddings_list)


def create_faiss_index(embeddings):
    """Create a FAISS index for fast similarity search."""
    dimension = embeddings.shape[1]
    nlist = min(100, max(1, len(embeddings) // 4))
    quantizer = faiss.IndexFlatL2(dimension)
    index = faiss.IndexIVFFlat(quantizer, dimension, nlist)
    index.train(embeddings)
    index.add(embeddings)
    index.nprobe = min(10, nlist)
    return index


def semantic_search(query, index, text_chunks, model):
    """Perform semantic search and return top 10 results with page numbers."""
    query_embedding = model.encode([query], convert_to_numpy=True).reshape(1, -1)
    distances, indices = index.search(query_embedding, 10)
    results = []
    for j, i in enumerate(indices[0]):
        if i < len(text_chunks):
            chunk_text, pages = text_chunks[i]
            results.append((chunk_text, pages))
    return results


def correct_spelling(query):
    """Correct the spelling of the query using TextBlob."""
    blob = TextBlob(query)
    corrected_query = str(blob.correct())
    return corrected_query


def extract_relevant_snippet(chunk_text, query, max_words=50):
    """Extract a relevant snippet from the chunk for highlighting."""
    sentences = re.split(r'(?<=[.!?])\s+', chunk_text)
    if not sentences:
        return chunk_text if len(chunk_text.split()) <= max_words else " ".join(chunk_text.split()[:max_words])

    query_embedding = model.encode([query], convert_to_numpy=True)

    best_score = -1
    best_start, best_end = 0, 0

    for i in range(len(sentences)):
        sent = sentences[i].strip()
        if sent:
            sent_embedding = model.encode([sent], convert_to_numpy=True)
            sim = np.dot(query_embedding, sent_embedding.T)[0][0] / (
                np.linalg.norm(query_embedding) * np.linalg.norm(sent_embedding)
            )
            if sim > best_score:
                best_score = sim
                best_start, best_end = i, i

        if i < len(sentences) - 1:
            pair_text = sent + ' ' + sentences[i + 1].strip()
            pair_embedding = model.encode([pair_text], convert_to_numpy=True)
            sim = np.dot(query_embedding, pair_embedding.T)[0][0] / (
                np.linalg.norm(query_embedding) * np.linalg.norm(pair_embedding)
            )
            if sim > best_score:
                best_score = sim
                best_start, best_end = i, i + 1

    snippet = ' '.join(sentences[best_start:best_end + 1])
    words = snippet.split()
    if len(words) > max_words:
        snippet = " ".join(words[:max_words])
    return snippet


def normalize_word(word):
    """Normalize word by converting to lowercase and stripping punctuation."""
    return word.lower().strip(string.punctuation)



from joblib import Parallel, delayed

def create_highlighted_pdf(original_pdf, results, output_pdf, query):
    """
    Create a highlighted PDF by parallelizing both snippet extraction and highlighting.
    """
    try:
        doc = fitz.open(original_pdf)
    except AttributeError:
        doc = fitz.Document(original_pdf)

    def process_chunk(chunk_text, pages):
        # Extract the snippet for this chunk (this is now parallelized)
        snippet = extract_relevant_snippet(chunk_text, query)
        snippet_words_norm = [normalize_word(w) for w in snippet.split()]

        # Highlight this snippet on all its pages
        for page_num in pages:
            page_index = page_num - 1
            try:
                page = doc[page_index]
                page_words_info = page.get_text("words")
                page_words_norm = [normalize_word(w[4]) for w in page_words_info]

                matcher = SequenceMatcher(None, page_words_norm, snippet_words_norm)
                match = matcher.find_longest_match(0, len(page_words_norm), 0, len(snippet_words_norm))

                if match.size > 0:
                    start = match.a
                    end = start + match.size
                    word_rects = [fitz.Rect(page_words_info[i][:4]) for i in range(start, end)]
                    highlight_rect = word_rects[0]
                    for rect in word_rects[1:]:
                        highlight_rect |= rect
                    page.add_highlight_annot(highlight_rect)
            except Exception as e:
                print(f"Error highlighting page {page_num}: {e}")

    # Parallelize across chunks
    Parallel(n_jobs=-1, backend="threading")(
        delayed(process_chunk)(chunk_text, pages) for chunk_text, pages in results
    )

    doc.save(output_pdf, garbage=4, deflate=True)

@app.route('/', methods=['GET', 'POST'])
@app.route('/upload', methods=['GET', 'POST'])
def upload():
    global index, text_chunks, pdf_path
    if request.method == 'POST':
        if 'file' not in request.files:
            flash('No file uploaded')
            return redirect(request.url)
        file = request.files['file']
        if file.filename == '':
            flash('No file selected')
            return redirect(request.url)
        if file and file.filename.endswith('.pdf'):
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], 'uploaded.pdf')
            file.save(filepath)
            paragraphs_with_refs = parse_pdf(filepath)
            text_chunks = chunk_text_by_paragraphs(paragraphs_with_refs)
            embeddings = get_embeddings_parallel(text_chunks, model, batch_size=64)
            index = create_faiss_index(embeddings)
            pdf_path = filepath
            flash('PDF processed successfully. You can now enter queries.')
            return redirect(url_for('query'))
        else:
            flash('Invalid file type')
            return redirect(request.url)
    return render_template('upload.html')


@app.route('/query', methods=['GET', 'POST'])
def query():
    global index, text_chunks, pdf_path
    if index is None:
        flash('Please upload a PDF first.')
        return redirect(url_for('upload'))

    if request.method == 'POST':
        query_text = request.form['query']
        corrected_query = correct_spelling(query_text)
        if corrected_query != query_text:
            flash(f'Did you mean: "{corrected_query}"? Click to use this suggestion.')

        try:
            results = semantic_search(query_text, index, text_chunks, model)
            original_pdf = pdf_path
            highlighted_pdf_path = os.path.join(app.config['UPLOAD_FOLDER'], 'highlighted.pdf')
            create_highlighted_pdf(original_pdf, results, highlighted_pdf_path, query_text)

            web_pdf_path = '/' + highlighted_pdf_path.replace(os.sep, '/')
            return render_template('query.html', results=results, pdf_path=web_pdf_path, query=query_text, corrected_query=corrected_query)
        except Exception as e:
            flash(f'Error processing query: {str(e)}')
            return redirect(url_for('query'))

    return render_template('query.html', results=None, query=None, corrected_query=None)


if __name__ == '__main__':
    app.run(debug=True)







