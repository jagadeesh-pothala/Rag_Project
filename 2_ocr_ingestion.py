import os
import requests
import uuid
import time
import re
from dotenv import load_dotenv
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
import fitz  # PyMuPDF
from PIL import Image
import io
import pytesseract
import hashlib

# Load environment variables
load_dotenv()

def get_apartment_type(text):
    """Extracts apartment type (e.g., 2bhk, 3bhk) from text."""
    match = re.search(r"\b(\d+(\.\d+)?)\s*BHK\b", text, re.IGNORECASE)
    if match:
        return f"{match.group(1)}bhk"
    return None

def main():
    # Configuration
    pdf_path = "static/Merushikhar-Brochure.pdf"
    chroma_host = os.getenv("CHROMA_HOST")
    chroma_api_key = os.getenv("CHROMA_API_KEY")
    chroma_tenant = os.getenv("CHROMA_TENANT", "default_tenant")
    chroma_database = os.getenv("CHROMA_DATABASE", "default_database")
    chroma_collection_name = os.getenv("CHROMA_collection", "Rag-Project-collection")
    image_output_dir = "extracted_images_ocr"
    
    # Configure Tesseract Path
    # Try to find tesseract in common locations if not in PATH
    tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
    if os.path.exists(tesseract_cmd):
        pytesseract.pytesseract.tesseract_cmd = tesseract_cmd
    else:
        # Fallback to default (assumes in PATH)
        pass

    if not all([chroma_host, chroma_api_key]):
        print("Error: Missing required environment variables.")
        return

    # Base URL for Chroma API
    base_url = f"https://{chroma_host}"
    headers = {
        "x-chroma-token": chroma_api_key,
        "Content-Type": "application/json"
    }

    # 1. Load PDF and Extract Content (Text via OCR + Images)
    if not os.path.exists(pdf_path):
        print(f"Error: File {pdf_path} not found.")
        return

    print(f"Processing {pdf_path} with OCR...")
    os.makedirs(image_output_dir, exist_ok=True)
    
    doc = fitz.open(pdf_path)
    
    text_docs = [] # Will hold Document objects (content+metadata)
    extracted_images = []
    
    for page_index, page in enumerate(doc):
        # --- OCR Extraction ---
        print(f"OCR Processing Page {page_index + 1}...")
        
        # Render page to image for OCR (zoom=2 for better quality)
        mat = fitz.Matrix(2, 2)
        pix = page.get_pixmap(matrix=mat)
        img_data = pix.tobytes("png")
        image = Image.open(io.BytesIO(img_data))
        
        # Run OCR
        page_text = pytesseract.image_to_string(image)
        
        # Create a "Document" like object/dict
        if page_text.strip():
            # Using a simple class or dict to mimic LangChain Document if needed
            # But let's stick to what split_documents expects.
            # actually recursive text splitter works on Langchain Documents.
            from langchain_core.documents import Document
            
            # Detect Apartment Type
            # Manual Overrides for specific pages where OCR might be ambiguous or incorrect
            MANUAL_PAGE_TYPES = {
                1: None, # Explicitly exclude Cover Page
                27: "mismatch_3.5bhk",
            }

            # Manual Overrides for specific IMAGES (filename based)
            # This allows mixed content on a single page.
            MANUAL_IMAGE_TYPES = {
                # Page 25 Overrides (Mixed 3.5BHK and 3BHK)
                "page_25_img_1.png": "3bhk",   # Unit 3
                "page_25_img_2.png": "3.5bhk", # Unit 2 - Correct
                "page_25_img_3.jpeg": "key_plan",   # Key Plane / Extra (JPEG)
                "page_25_img_4.jpeg": "extra",  # Extra? (JPEG)

                # Page 29 Overrides (Mixed 2BHK and 3.5BHK)
                "page_29_img_1.png": "3.5bhk", # Unit 4 - Correct
                "page_29_img_2.jpeg": "2bhk",   # Unit 1 - Correct (JPEG)
                "page_29_img_3.png": "2bhk",
                "page_29_img_4.jpeg": "2bhk", # (JPEG)
                
                # Page 28 Overrides (Mixed 2.5BHK & 3BHK)
                "page_28_img_1.png": "3bhk",
                "page_28_img_2.png": "2.5bhk",
                "page_28_img_3.jpeg": "2.5bhk",
                "page_28_img_4.jpeg": "key_plan",
            }
            
            apartment_type = None
            if (page_index + 1) in MANUAL_PAGE_TYPES:
                apartment_type = MANUAL_PAGE_TYPES[page_index + 1]
                if apartment_type:
                    print(f"  [!] Manual Override for Page {page_index + 1}: {apartment_type}")
                else:
                    print(f"  [!] Manual Override for Page {page_index + 1}: SKIPPED (None)")
            else:
                apartment_type = get_apartment_type(page_text)
                
            metadata = {"source": pdf_path, "page": page_index + 1}
            # Only add apartment type if it exists (allows skipping)
            if apartment_type:
                metadata["apartment_type"] = apartment_type
                print(f"  Detected Apartment Type for Page {page_index + 1}: {apartment_type}")

            text_docs.append(Document(
                page_content=page_text,
                metadata=metadata
            ))
        else:
            print(f"No text found on page {page_index + 1}")

        # --- Image Extraction (Updated with Snapshot Fallback) ---
        image_list = page.get_images(full=True)
        
        # Snapshot Logic for Vector Pages (e.g., 4BHK on Pg 30, 31)
        # If we detected an apartment type but found no images, it's likely a vector floor plan.
        use_snapshot = False
        if len(image_list) == 0 and apartment_type:
             print(f"  [!] Page {page_index+1} ({apartment_type}) has no images. Taking Page Snapshot.")
             # Render page as image
             pix = page.get_pixmap(matrix=fitz.Matrix(2, 2)) # 2x zoom for clarity
             snapshot_filename = f"page_{page_index + 1}_snapshot.png"
             snapshot_filepath = os.path.join(image_output_dir, snapshot_filename)
             pix.save(snapshot_filepath)
             
             # Create a dummy 'image' entry to process in the loop below
             # We mock the structure of image_list output although we don't need 'img' object
             use_snapshot = True
        
        # Loop over images (original list OR our single snapshot)
        items_to_process = image_list if not use_snapshot else ["SNAPSHOT"]
        
        for img_index, img in enumerate(items_to_process):
            if not use_snapshot:
                xref = img[0]
                base_image = doc.extract_image(xref)
                image_bytes = base_image["image"]
                image_ext = base_image["ext"]
                image_filename = f"page_{page_index + 1}_img_{img_index + 1}.{image_ext}"
                image_filepath = os.path.join(image_output_dir, image_filename)
                
                with open(image_filepath, "wb") as f:
                    f.write(image_bytes)
            else:
                # Snapshot already saved above
                image_filename = f"page_{page_index + 1}_snapshot.png"
                image_filepath = os.path.join(image_output_dir, image_filename)
                
            img_metadata = {
                "image_path": image_filepath,
                "page": page_index + 1,
                "source": pdf_path,
                "type": "image"
            }
            
            # Determine Apartment Type for Image
            # 1. Check specific image override
            if image_filename in MANUAL_IMAGE_TYPES:
                img_metadata["apartment_type"] = MANUAL_IMAGE_TYPES[image_filename]
                print(f"  [!] Image Override for {image_filename}: {MANUAL_IMAGE_TYPES[image_filename]}")
            # 2. Fallback to page-level type
            elif apartment_type:
                img_metadata["apartment_type"] = apartment_type

            extracted_images.append(img_metadata)
            
            # --- IMAGE LEVEL OCR ---
            # Run OCR on the extracted image itself to capture text that might be garbled in full-page OCR
            try:
                # Open the generic image we just saved
                with Image.open(image_filepath) as pil_img:
                    img_text = pytesseract.image_to_string(pil_img).strip()
                    
                if img_text and len(img_text) > 10: # Filter out noise
                    print(f"  [+] Extracted {len(img_text)} chars from image {image_filename}")
                    
                    # Create a separate document for this image text
                    # We link it to the image via metadata
                    img_text_metadata = img_metadata.copy()
                    img_text_metadata["type"] = "image_text" # distinctive type
                    img_text_metadata["parent_image"] = image_filename
                    
                    text_docs.append(Document(
                        page_content=f"Text extracted from Image {image_filename}:\n{img_text}",
                        metadata=img_text_metadata
                    ))
            except Exception as e:
                print(f"  [!] Failed to OCR image {image_filename}: {e}")
            # -----------------------

    print(f"OCR Complete. Extracted text from {len(text_docs)} pages.")
    print(f"Extracted {len(extracted_images)} images.")

    # 2. Split Text
    print("Splitting text...")
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    text_splits = text_splitter.split_documents(text_docs)
    
    # Add 'type' metadata to text splits and ensure correct metadata propagation
    for split in text_splits:
        split.metadata["type"] = "text"
        
    print(f"Created {len(text_splits)} text chunks.")

    # 3. Initialize Embeddings (CLIP for both text and image)
    print("Initializing embeddings (CLIP)...")
    model = SentenceTransformer('sentence-transformers/clip-ViT-B-32')

    # 4. Generate Embeddings
    print("Generating text embeddings...")
    text_contents = [doc.page_content for doc in text_splits]
    if text_contents:
        text_embeddings = model.encode(text_contents).tolist()
    else:
        text_embeddings = []
    
    print("Generating image embeddings...")
    image_embeddings = []
    valid_images = [] 
    
    for img_meta in extracted_images:
        try:
            image = Image.open(img_meta["image_path"])
            emb = model.encode(image).tolist()
            image_embeddings.append(emb)
            valid_images.append(img_meta)
        except Exception as e:
            print(f"Failed to embed image {img_meta['image_path']}: {e}")

    # Combine data
    all_embeddings = text_embeddings + image_embeddings
    all_documents = text_contents + [f"Image: {os.path.basename(img['image_path'])}" for img in valid_images]
    all_metadatas = [doc.metadata for doc in text_splits] + valid_images
    # Generate IDs
    # Use deterministic IDs based on content hash to prevent duplicates on re-ingestion
    text_ids = [hashlib.md5(content.encode('utf-8')).hexdigest() for content in text_contents]
    
    image_ids = [f"{os.path.basename(pdf_path)}-p{img['page']}-i{i}" for i, img in enumerate(valid_images)]
    all_ids = text_ids + image_ids
    
    print(f"Total items to ingest: {len(all_ids)}")
    
    if not all_ids:
        print("Nothing to ingest.")
        return

    # 5. Get or Create Collection
    print(f"Re-creating collection '{chroma_collection_name}'...")
    
    collection_path = f"/api/v2/tenants/{chroma_tenant}/databases/{chroma_database}/collections"
    
    # First, try to DELETE it to ensure fresh start (remove old zombies)
    try:
        # 1. Get ID
        get_resp = requests.get(f"{base_url}{collection_path}", headers=headers)
        if get_resp.status_code == 200:
            for col in get_resp.json():
                if col["name"] == chroma_collection_name:
                    print(f"Downloading existing collection {col['id']} (DELETE)...")
                    del_resp = requests.delete(f"{base_url}{collection_path}/{col['name']}", headers=headers)
                    if del_resp.status_code != 200:
                         # Fallback try delete by ID if name fails or API differences
                         requests.delete(f"{base_url}{collection_path}/{col['id']}", headers=headers)
                    break
    except Exception as e:
        print(f"Warning: Failed to delete collection: {e}")

    payload_create = {
        "name": chroma_collection_name,
        "get_or_create": True,
    }
    
    collection_id = None
    try:
        resp = requests.post(f"{base_url}{collection_path}", json=payload_create, headers=headers)
        resp.raise_for_status()
        collection_data = resp.json()
        collection_id = collection_data["id"]
        print(f"Collection ID: {collection_id}")
    except requests.exceptions.RequestException as e:
        print(f"Error creating/getting collection: {e}")
        if hasattr(e, 'response') and e.response is not None:
             print(f"Response: {e.response.text}")
        return

    # 6. Add Documents
    print("Upserting documents to ChromaDB...")
    add_path = f"{collection_path}/{collection_id}/upsert"
    
    batch_size = 50
    total_added = 0
    
    for i in range(0, len(all_ids), batch_size):
        end_idx = min(i + batch_size, len(all_ids))
        
        batch_ids = all_ids[i:end_idx]
        batch_embeddings = all_embeddings[i:end_idx]
        batch_documents = all_documents[i:end_idx]
        batch_metadatas = all_metadatas[i:end_idx]
        
        add_payload = {
            "ids": batch_ids,
            "embeddings": batch_embeddings,
            "documents": batch_documents,
            "metadatas": batch_metadatas
        }
        
        try:
            add_resp = requests.post(
                f"{base_url}{add_path}",
                json=add_payload,
                headers=headers
            )
            add_resp.raise_for_status()
            total_added += len(batch_ids)
            print(f"Added batch {i}-{end_idx} ({len(batch_ids)} items)")
        except requests.exceptions.RequestException as e:
            print(f"Error adding batch {i}: {e}")
            if hasattr(e, 'response') and e.response is not None:
                print(f"Response: {e.response.text}")
            
    print(f"Ingestion complete. Total added: {total_added}/{len(all_ids)}")

if __name__ == "__main__":
    main()


