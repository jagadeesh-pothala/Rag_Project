# Catalogue Intelligence Assistant - Project Overview

## 1. File Descriptions

### `2_ocr_ingestion.py` (The "Ingestion Engine")
**What it does:** This is the setup script. It reads your PDF brochure (`Merushikhar-Brochure.pdf`), uses OCR (Optical Character Recognition) to read text from every page, and extracts all the images. It then converts this text and images into mathematical "vectors" (embeddings) and saves them into the database.
**Why it exists:** The AI cannot read a raw PDF file efficiently during a chat. This script transforms the PDF into a searchable format (vectors) once so the app can search it instantly later.

### `app.py` (The "Web Interface")
**What it does:** This is the main application that runs in your browser. It takes your question, searches the database for relevant text and images, sends that context to the AI (Groq/Llama), and displays the final answer with images.
**Why it exists:** To give you a friendly visual interface to interact with your data.

### `interactive_search.py` (The "Testing Tool")
**What it does:** A simple command-line tool to test the search engine directly. You type a query, and it shows you exactly what text or images the database finds, without using the AI to write a sentence.
**Why it exists:** Useful for debugging. If the AI gives a wrong answer, you use this to check if the search is failing (finding the wrong info) or if the AI is failing (misinterpreting the info).

### `.env` (Configuration)
**What it does:** A secure file that holds your passwords and API keys (like `GROQ_API_KEY`, `CHROMA_API_KEY`).
**Why it exists:** To keep sensitive keys separate from your code for security.

## 2. Where is the Data Stored?
Your data is split into two places:

### A. Images (Local Storage)
*   **Location:** `d:\Rag-Project\extracted_images_ocr\`
*   **What is stored here:** The actual `.png` and `.jpeg` image files extracted from the PDF.
*   **Note:** The database does not store the actual image files. It only stores the file path (e.g., `extracted_images_ocr/page_10_img_1.jpeg`). When the app needs to show an image, it looks up the path in the database and then loads the file from this folder.

### B. Text & Embeddings (Vector Database)
*   **Location:** ChromaDB (Remote Server defined by `CHROMA_HOST`).
*   **What is stored here:**
    *   **Text:** The actual text paragraphs extracted from the PDF are stored here.
    *   **Embeddings:** Numerical representations (vectors) of both the text and the images. This allows the system to understand that a picture of a "gym" is related to the word "fitness".
    *   **Metadata:** Information about where the data came from (e.g., "Page 30", "Apartment Type: 4BHK", "Image Path").

## 3. Technology Stack

### Core Infrastructure
*   **Python:** The primary programming language used for all scripts and the application logic.

### Artificial Intelligence (AI) & LLMs
*   **Groq API:** Used to access the Llama 3 Large Language Model (LLM). This provides the intelligence to answer user questions in natural language.
*   **Sentence Transformers (HuggingFace):** Specifically the `clip-ViT-B-32` model. This is a "Multimodal" model that turns both Text and Images into the same "vector language," allowing you to search for images using text descriptions.

### Database (RAG - Retrieval Augmented Generation)
*   **ChromaDB:** A "Vector Database" specifically designed for AI. It stores the mathematical representations (embeddings) of your brochure's text and images, allowing for "semantic search" (searching by meaning rather than just keywords).

### User Interface (Frontend)
*   **Streamlit:** A Python framework that turns data scripts into shareable web apps. It powers the web interface where you see the chat box, confidence score, and image results.

### Data Processing & Ingestion
*   **PyMuPDF (fitz):** A library for high-performance PDF processing. Used to open the brochure and render pages as images.
*   **Tesseract OCR (pytesseract):** An Optical Character Recognition engine. It "reads" the text from the images of your PDF pages, which is crucial for handling scanned documents or image-heavy brochures.
*   **Pillow (PIL):** The standard Python Imaging Library, used for manipulating and saving the extracted images.

## Summary Architecture Flow
1.  **Ingestion:** PDF --> PyMuPDF + Tesseract (extract content) --> CLIP Model (create vectors) --> ChromaDB (store vectors)
2.  **Query:** User Query --> Streamlit --> CLIP Model --> ChromaDB (find match) --> Groq/Llama 3 (generate answer) --> Streamlit (display)
