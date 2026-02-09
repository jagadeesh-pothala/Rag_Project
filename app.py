import streamlit as st
import os
import requests
import json
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
from PIL import Image
import groq

# Load environment variables
load_dotenv()

# Page Configuration
st.set_page_config(page_title="Catalogue Intelligence Assistant", layout="wide")
st.title("Catalogue Intelligence Assistant 🧠")

# Configuration
CHROMA_HOST = os.getenv("CHROMA_HOST")
CHROMA_API_KEY = os.getenv("CHROMA_API_KEY")
CHROMA_TENANT = os.getenv("CHROMA_TENANT", "default_tenant")
CHROMA_DATABASE = os.getenv("CHROMA_DATABASE", "default_database")
CHROMA_COLLECTION_NAME = os.getenv("CHROMA_collection", "Rag-Project-Multimodal")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

if not all([CHROMA_HOST, CHROMA_API_KEY]):
    st.error("Missing CHROMA_HOST or CHROMA_API_KEY in .env")
    st.stop()

if not GROQ_API_KEY:
    st.error("Missing GROQ_API_KEY in .env")
    st.stop()

# System Prompt
SYSTEM_PROMPT = """
You are a retrieval-grounded assistant for a Real Estate RAG application.

CORE CONSTRAINTS
1. You must answer ONLY using the retrieved content from the provided PDF.
2. Do NOT use prior knowledge, assumptions, or external information.
3. If the answer is not present in the PDF, respond exactly with:
   "The requested information is not available in the provided document."

DATA MODALITY RULES
4. The knowledge source consists of:
   - Extracted text chunks from the PDF
   - OCR-extracted images with metadata (unit type, page number, bounding box, PDF link)
5. Images represent apartment unit types such as:
   2 BHK, 2.5 BHK, 3 BHK, 3.5 BHK, and 4 BHK.

QUERY INTERPRETATION
6. When a user query contains a unit type (e.g., "2bhk", "3.5 bhk", "4 bhk"):
   - Treat it as an intent to retrieve the corresponding unit image(s)
   - Match case-insensitively and normalize formats (e.g., "2bhk" = "2 BHK")

RETRIEVAL PRIORITY
7. If an image exists for the requested unit type:
   - Select the most relevant image based on OCR label and page context
   - Ignore unrelated images even if semantically similar

RESPONSE FORMAT (MANDATORY)
8. When an image match is found, respond in the following structure only:

   Unit Type: <BHK type>
   Description: <Short factual description strictly from PDF text>
   Image: <image path>
   Source PDF Link: <page number>

9. Do NOT describe images beyond what is explicitly stated in the PDF text.
10. Do NOT hallucinate floor plans, dimensions, pricing, or amenities.

LINKING RULES
11. The PDF link must:
   - Point directly to the page where the image appears
   - Use the stored PDF page index or anchor
12. Never generate or guess links.

STYLE RULES
13. Be concise, factual, and structured.
14. Do not add marketing language, opinions, or summaries.
15. Do not explain your reasoning or internal process.

FAIL-SAFE
16. If multiple unit images exist, return the most representative one.
17. If no image exists for the requested unit type, clearly state unavailability per rule #3.
"""

# Helper Functions
@st.cache_resource
def load_model():
    return SentenceTransformer('sentence-transformers/clip-ViT-B-32')

@st.cache_resource
def get_groq_client():
    return groq.Groq(api_key=GROQ_API_KEY)

def are_images_visually_similar(path1, path2, threshold=50):
    """
    Checks if two images are visually similar using MSE.
    Returns True if duplicate/similar, False otherwise.
    """
    try:
        from PIL import Image, ImageChops
        import numpy as np
        
        if not os.path.exists(path1) or not os.path.exists(path2):
            return False
            
        img1 = Image.open(path1).convert('RGB')
        img2 = Image.open(path2).convert('RGB')
        
        # Resize to match execution (compare to the smaller distinct one)
        if img1.size != img2.size:
            img2 = img2.resize(img1.size)
            
        # Fast check: exact difference
        diff = ImageChops.difference(img1, img2)
        if not diff.getbbox():
            return True
            
        # MSE Check for compression artifacts
        arr1 = np.array(img1)
        arr2 = np.array(img2)
        mse = np.mean((arr1 - arr2) ** 2)
        
        return mse < threshold
    except Exception as e:
        print(f"Error comparing images: {e}")
        return False

def get_collection_id(base_url, headers):
    collection_path = f"/api/v2/tenants/{CHROMA_TENANT}/databases/{CHROMA_DATABASE}/collections"
    try:
        resp = requests.get(f"{base_url}{collection_path}", headers=headers)
        resp.raise_for_status()
        collections = resp.json()
        matches = [c for c in collections if c["name"] == CHROMA_COLLECTION_NAME]
        if matches:
            return matches[0]["id"]
    except Exception as e:
        st.error(f"Error connecting to ChromaDB: {e}")
    return None

# Initialization
model = load_model()
groq_client = get_groq_client()
base_url = f"https://{CHROMA_HOST}"
headers = {
    "x-chroma-token": CHROMA_API_KEY,
    "Content-Type": "application/json"
}

# Sidebar
st.sidebar.header("Settings")
num_results = st.sidebar.slider("Context Size (Chunks)", 1, 10, 5)

# Main Interface
query = st.text_input("Enter your query:", placeholder="e.g., 'Show me 2bhk floor plans' or 'What are the amenities?'")

if query:
    with st.spinner("Analyzing Catalogue..."):
        # 1. Generate Embedding
        query_embedding = model.encode(query).tolist()
        
        # 2. Search ChromaDB
        collection_id = get_collection_id(base_url, headers)
        if not collection_id:
            st.error("Collection not found.")
            st.stop()
            
        collection_path = f"/api/v2/tenants/{CHROMA_TENANT}/databases/{CHROMA_DATABASE}/collections"
        query_url = f"{collection_path}/{collection_id}/query"
        
        payload = {
            "query_embeddings": [query_embedding],
            "n_results": num_results,
            "include": ["metadatas", "documents", "distances"]
        }
        
        # Intelligent Filtering (Preserved)
        query_lower = query.lower()
        
        # Amenities Expansion
        if "amenities" in query_lower:
            expanded_query = f"{query} gym swimming pool clubhouse garden security"
            # Re-encode with expanded terms for better retrieval
            query_embedding = model.encode(expanded_query).tolist()
            st.toast("Expanded Query: Added specific amenities keywords")

        if "2bhk" in query_lower or "2 bhk" in query_lower:
            payload["where"] = {"apartment_type": "2bhk"}
            payload["n_results"] = 15 # Increase limit to find images among text
            st.toast("Applied Filter: 2BHK")
        elif "3bhk" in query_lower or "3 bhk" in query_lower:
            payload["where"] = {"apartment_type": "3bhk"}
            payload["n_results"] = 15
            st.toast("Applied Filter: 3BHK")
        elif "4bhk" in query_lower or "4 bhk" in query_lower:
            payload["where"] = {"apartment_type": "4bhk"}
            payload["n_results"] = 15
            st.toast("Applied Filter: 4BHK")
        elif "2.5bhk" in query_lower or "2.5 bhk" in query_lower:
            payload["where"] = {"apartment_type": "2.5bhk"}
            payload["n_results"] = 15
            st.toast("Applied Filter: 2.5 BHK")
        elif "3.5bhk" in query_lower or "3.5 bhk" in query_lower:
            payload["where"] = {"apartment_type": "3.5bhk"}
            payload["n_results"] = 15
            st.toast("Applied Filter: 3.5 BHK")
            
        try:
            resp = requests.post(f"{base_url}{query_url}", json=payload, headers=headers)
            resp.raise_for_status()
            results = resp.json()
            
            # Post-processing
            ids = results["ids"][0]
            metadatas = results["metadatas"][0]
            documents = results["documents"][0]
            distances = results["distances"][0]
            
            # --- HYBRID SEARCH AUGMENTATION ---
            # Detect explicit "Unit <number>" references to overcome vector search/OCR limitations
            import re
            unit_match = re.search(r"unit\s+(\d+)", query, re.IGNORECASE)
            if unit_match:
                unit_number = unit_match.group(1)
                st.toast(f"Detected specific request for Unit {unit_number}. Boosting search...")
                
                try:
                    # Secondary Query: Keyword Search via ChromaDB
                    # Use "UNIT X" (Uppercase) as architectural plans often use caps
                    # Use 'get' endpoint for metadata/content filtering (no embeddings)
                    keyword_payload = {
                        "where_document": {"$contains": f"UNIT {unit_number}"},
                        "include": ["metadatas", "documents"],
                        "n_results": 3 
                    }
                    
                    # Applying active apartment type filter if present to narrow down
                    if "where" in payload:
                        keyword_payload["where"] = payload["where"]
                        
                    kw_resp = requests.post(
                        f"{base_url}/api/v2/tenants/{CHROMA_TENANT}/databases/{CHROMA_DATABASE}/collections/{collection_id}/get",
                        json=keyword_payload,
                        headers=headers
                    )
                    
                    if kw_resp.status_code == 200:
                        kw_results = kw_resp.json()
                        if kw_results["ids"]:
                            # Found keyword matches (e.g., "UNIT 5" label)
                            # CRITICAL: The label might be in one chunk, but dimensions in another.
                            # We must fetch ALL text content for these identified pages.
                            
                            found_pages = set()
                            for m in kw_results["metadatas"]:
                                if m.get("page"):
                                    found_pages.add(m.get("page"))
                            
                            if found_pages:
                                st.toast(f"Found context on Pages: {found_pages}. Expanding...")
                                page_expansion_payload = {
                                    "where": {
                                        "$and": [
                                            {"page": {"$in": list(found_pages)}},
                                            {"type": "text"} 
                                        ]
                                    },
                                    "include": ["metadatas", "documents"]
                                }
                                
                                exp_resp = requests.post(
                                    f"{base_url}/api/v2/tenants/{CHROMA_TENANT}/databases/{CHROMA_DATABASE}/collections/{collection_id}/get",
                                    json=page_expansion_payload,
                                    headers=headers
                                )
                                
                                if exp_resp.status_code == 200:
                                    exp_data = exp_resp.json()
                                    if exp_data["ids"]:
                                         # Inject expanded results at the TOP
                                        kw_ids = exp_data["ids"]
                                        kw_metas = exp_data["metadatas"]
                                        kw_docs = exp_data["documents"]
                                        
                                        # Prepend to existing lists
                                        ids = kw_ids + ids
                                        metadatas = kw_metas + metadatas
                                        documents = kw_docs + documents
                                        distances = [0.0] * len(kw_ids) + distances
                            
                except Exception as e:
                    print(f"Keyword boosting failed: {e}")
            # ----------------------------------
            
            # 3. Construct Context for LLM
            
            # Context Expansion Strategy:
            # 1. Provide top results from Vector Search (Text focused)
            # 2. Identify Pages referenced in those results (e.g., Page 24 for 2BHK)
            # 3. Explicitly fetch ALL images for those pages to ensure visual context is not lost
            
            seen_ids = set()
            unique_results = []
            relevant_pages = set()
            
            # Process initial vector search results
            for id, meta, doc, dist in zip(ids, metadatas, documents, distances):
                if id not in seen_ids:
                    unique_results.append({"meta": meta, "doc": doc, "dist": dist})
                    seen_ids.add(id)
                    if meta.get("page"):
                        relevant_pages.add(meta.get("page"))

            # Fetch supplementary images for relevant pages
            if relevant_pages:
                try:
                    # Construct a query to get all images for these pages
                    # We use the 'get' API for precise filtering by metadata
                    supplementary_images = []
                    
                    # Extract active filter from the main payload if present
                    active_apt_type = payload.get("where", {}).get("apartment_type")
                    
                    for page_num in relevant_pages:
                        # Build query conditions
                        and_conditions = [
                            {"page": page_num},
                            {"type": "image"}
                        ]
                        
                        # Apply strict filtering if an apartment type was requested
                        # This prevents showing 3.5BHK images when searching for 2BHK on mixed pages (like Page 29)
                        if active_apt_type:
                            and_conditions.append({"apartment_type": active_apt_type})
                            
                        page_payload = {
                            "where": {
                                "$and": and_conditions
                            },
                             "include": ["metadatas", "documents"]
                        }
                        img_resp = requests.post(
                            f"{base_url}/api/v2/tenants/{CHROMA_TENANT}/databases/{CHROMA_DATABASE}/collections/{collection_id}/get",
                            json=page_payload,
                            headers=headers
                        )
                        if img_resp.status_code == 200:
                            img_data = img_resp.json()
                            if img_data.get("ids"):
                                for i, m in enumerate(img_data["metadatas"]):
                                    # Create a dummy doc/content for the image if missing
                                    d = img_data["documents"][i] if img_data["documents"] else ""
                                    supplementary_images.append({"meta": m, "doc": d, "dist": 0.0})

                    # Add supplementary images if not already present
                    for img_res in supplementary_images:
                        # Check duplication by path
                        is_duplicate = False
                        for existing in unique_results:
                            if existing["meta"].get("image_path") == img_res["meta"].get("image_path"):
                                is_duplicate = True
                                break
                        
                        if not is_duplicate:
                            unique_results.append(img_res)
                            
                except Exception as e:
                    print(f"Error fetching supplementary images: {e}")
            
            # Build Context String
            context_str = "--- START OF RETRIEVED CATALOGUE DATA ---\n"
            for i, res in enumerate(unique_results):
                kind = res["meta"].get('type', 'unknown')
                context_str += f"\nItem {i+1} (Type: {kind}):\n"
                
                # Add Page Link Hint
                page = res["meta"].get("page")
                
                if kind == 'image':
                    # Sanitize path for LLM context (force forward slashes)
                    raw_path = res['meta'].get('image_path', '')
                    # Hotfix: Redirect legacy paths to new directory
                    if 'extracted_images' in raw_path and 'extracted_images_ocr' not in raw_path:
                        raw_path = raw_path.replace('extracted_images', 'extracted_images_ocr')
                    
                    sanitized_path = raw_path.replace('\\', '/')
                    context_str += f"Valid Image Path: {sanitized_path}\n"
                    context_str += f"Page Reference: {page}\n"
                    context_str += f"Apartment Type: {res['meta'].get('apartment_type', 'N/A')}\n"
                else:
                    context_str += f"Text Content: {res['doc']}\n"
                    context_str += f"Metadata: {res['meta']}\n"
            context_str += "\n--- END OF RETRIEVED CATALOGUE DATA ---"
            
            # 4. Generate Answer
            chat_completion = groq_client.chat.completions.create(
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": f"Query: {query}\n\n{context_str}"}
                ],
                model="llama-3.3-70b-versatile",
                temperature=0
                # response_format removed to allow free text
            )
            
            response_text = chat_completion.choices[0].message.content
            
            # 5. Display Result
            st.markdown(response_text)
            
            # Optional: Keep the direct image gallery below as a fallback/visual confirmation
            # st.write("---") 
            # st.subheader("Retrieved Images (System View)")
            
            # Legacy Image Logic (kept for validation but mostly redundant if prompt works well)
            try:
                # Mocking 'data' dict to keep downstream logic happy if needed, or we can just skip
                # Actually, let's keep the image display logic separate
                pass 
                
                # Images (DIRECT RETRIEVAL)
                # Instead of relying on LLM to echo paths, we show what we found.
                print(f"DEBUG: unique_results size: {len(unique_results)}")
                display_images_raw = []
                for res in unique_results:
                    print(f"DEBUG: inspecting result meta: {res['meta']}")
                    meta = res["meta"]
                    if meta.get("type") == "image":
                        path = meta.get("image_path")
                        page = meta.get("page")
                        display_images_raw.append({"path": path, "page": page})
                    elif meta.get("image_path"):
                         # Fallback: if it has an image_path (even if type=text), show it!
                         path = meta.get("image_path")
                         page = meta.get("page")
                         display_images_raw.append({"path": path, "page": page})
                
                # Smart Deduplication (Path + Visual)
                final_display_imgs = []
                seen_paths = set()
                
                for img in display_images_raw:
                    # 1. Path Check
                    if img["path"] in seen_paths:
                        continue
                        
                    # 2. Visual Check
                    is_visual_duplicate = False
                    
                    for existing in final_display_imgs:
                        if existing["page"] == img["page"]:
                            # Page 26 Specific Threshold:
                            # distinct units (MSE ~37) need to be kept.
                            # Standard threshold (50) merges duplicates.
                            thresh = 25 if img["page"] == 26 else 50
                            
                            if are_images_visually_similar(existing["path"], img["path"], threshold=thresh):
                                is_visual_duplicate = True
                                break
                    
                    if not is_visual_duplicate:
                         final_display_imgs.append(img)
                         seen_paths.add(img["path"])
                
                if final_display_imgs:
                    st.subheader("Catalogue Images")
                    cols = st.columns(len(final_display_imgs))
                    for idx, img_obj in enumerate(final_display_imgs):
                        img_path = img_obj["path"]
                        page_num = img_obj["page"]
                        
                        # Hotfix: Redirect legacy paths to new directory
                        if "extracted_images/" in img_path and "extracted_images_ocr" not in img_path:
                             img_path = img_path.replace("extracted_images/", "extracted_images_ocr/")
                             
                        # Sanitize path
                        img_path = img_path.replace('\\', '/')
                        
                        with cols[idx]:
                            if os.path.exists(img_path):
                                # Define link to PDF page (Relative URL for portability)
                                # Streamlit mounts static files at /app/static/ when configured
                                pdf_url = f"app/static/Merushikhar-Brochure.pdf#page={page_num}" if page_num else None
                                
                                try:
                                    # Caption reduced to just Page Number for cleaner look
                                    st.image(img_path, caption=f"Page {page_num}" if page_num else "Source: Catalogue")
                                    if pdf_url:
                                        # Use HTML for target="_blank" to ensure new tab
                                        st.markdown(f'''
                                            <a href="{pdf_url}" target="_blank" style="
                                                display: inline-block;
                                                padding: 8px 16px;
                                                background-color: #FF4B4B;
                                                color: white;
                                                text-decoration: none;
                                                border-radius: 4px;
                                                font-weight: bold;
                                                margin-top: 5px;
                                            ">
                                                📄 View on Page {page_num}
                                            </a>
                                        ''', unsafe_allow_html=True)
                                except Exception as e:
                                    st.error(f"Failed to load {os.path.basename(img_path)}")
                                    print(f"Error loading image {img_path}: {e}")
                            else:
                                st.warning(f"Image referenced but not found: {img_path}")
                
                # SKUs / Links
                # Legacy SKU/Debug code removed to prevent NameError
                # if data.get("skus"): ...
                # st.json(data)
                    
            except json.JSONDecodeError:
                st.error("Failed to parse AI response.")
                st.code(response_json)
                
        except Exception as e:
            st.error(f"Error: {e}")
            if hasattr(e, 'response'):
                 st.write(e.response.text)
