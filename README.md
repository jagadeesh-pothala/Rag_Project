# Catalogue Intelligence Assistant 🧠

A Retrieval-Augmented Generation (RAG) application for querying real estate catalogues.

## Features
- **Multimodal Search**: Retrieve relevant text and images (floor plans) from PDF brochures.
- **Smart Filtering**: Filter by apartment type (2BHK, 3BHK, etc.).
- **Interactive UI**: Built with Streamlit for a chat-like experience.

## Setup

1. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

2. **Environment Variables**:
   Create a `.env` file with the following keys:
   ```
   CHROMA_HOST=...
   CHROMA_API_KEY=...
   CHROMA_TENANT=...
   CHROMA_DATABASE=...
   CHROMA_collection=...
   GROQ_API_KEY=...
   ```

3. **Run the App**:
   ```bash
   streamlit run app.py
   ```

## Project Structure
- `app.py`: Main application logic.
- `2_ocr_ingestion.py`: Script for ingesting PDFs (OCR + Embeddings).
- `extracted_images_ocr/`: Directory for extracted images.
