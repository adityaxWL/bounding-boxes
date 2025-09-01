from fastapi import FastAPI, UploadFile, File, HTTPException, Form
from fastapi.responses import StreamingResponse
import pdfplumber
import io
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import json
import requests
import base64
import os
from dotenv import load_dotenv
import pytesseract
import re

# Load environment variables
load_dotenv()

app = FastAPI()

@app.post("/extract-text/")
async def extract_text_from_pdf(file: UploadFile = File(...)):
    try:
        contents = await file.read()
        with pdfplumber.open(io.BytesIO(contents)) as pdf:
            text = ""
            for page in pdf.pages:
                text += page.extract_text() or ""
        return {"filename": file.filename, "text": text}
    except Exception as e:
        return {"error": str(e)}

@app.post("/analyze-document/")
async def analyze_document_complete(file: UploadFile = File(...)):
    """
    Complete document analysis combining bounding box extraction and layout analysis.
    Returns page bounding boxes and detected segments with classes in [x,y,w,h] format.
    Classes: {0:"Background", 1:"Text", 2:"Title", 3:"List", 4:"Table", 5:"Figure"}
    """
    try:
        contents = await file.read()
        results = []
        
        with pdfplumber.open(io.BytesIO(contents)) as pdf:
            for page_num, page in enumerate(pdf.pages):
                # Page bounding box information
                page_bbox = {
                    "x0": page.bbox[0],
                    "y0": page.bbox[1],
                    "x1": page.bbox[2],
                    "y1": page.bbox[3],
                    "width": page.width,
                    "height": page.height,
                }
                
                # Convert page to image for deskewing if needed
                page_image = page.to_image(resolution=150)
                img_array = np.array(page_image.original)
                
                # Detect and correct skew
                skew_angle = detect_deskew_angle(img_array)
                if abs(skew_angle) > 0.5:
                    deskewed_img = deskew_image(img_array, skew_angle)
                    # Note: In a full implementation, you'd need to adjust coordinates
                    # based on the deskewing transformation
                
                # Analyze layout
                segments = analyze_layout_simple(page)
                
                # Add background segment covering the whole page
                if segments:  # Only add if there are other segments
                    segments.insert(0, {
                        "bbox": [0.0, 0.0, float(page.width), float(page.height)],
                        "class": 0,  # Background
                        "confidence": 1.0
                    })
                
                page_result = {
                    "page_number": page_num + 1,
                    "page_bbox": page_bbox,
                    "skew_angle": skew_angle,
                    "segments": segments
                }
                results.append(page_result)
        
        return {
            "filename": file.filename,
            "pages": results,
            "class_mapping": {
                "0": "Background",
                "1": "Text", 
                "2": "Title",
                "3": "List",
                "4": "Table",
                "5": "Figure"
            }
        }
    except Exception as e:
        return {"error": str(e)}

def detect_deskew_angle(image):
    """Detect skew angle of document image using Hough line transform."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 50, 150, apertureSize=3)
    lines = cv2.HoughLines(edges, 1, np.pi/180, 100)
    
    if lines is not None:
        angles = []
        for line in lines[:10]:  # Use first 10 lines
            rho, theta = line[0]
            angle = np.degrees(theta) - 90
            angles.append(angle)
        
        # Return median angle to avoid outliers
        return float(np.median(angles)) if angles else 0.0
    return 0

def deskew_image(image, angle):
    """Deskew image by rotating it by the given angle."""
    if abs(angle) < 0.5:  # Skip if angle is too small
        return image
    
    h, w = image.shape[:2]
    center = (w // 2, h // 2)
    M = cv2.getRotationMatrix2D(center, angle, 1.0)
    
    # Calculate new dimensions after rotation
    cos = np.abs(M[0, 0])
    sin = np.abs(M[0, 1])
    new_w = int((h * sin) + (w * cos))
    new_h = int((h * cos) + (w * sin))
    
    # Adjust translation
    M[0, 2] += (new_w / 2) - center[0]
    M[1, 2] += (new_h / 2) - center[1]
    
    return cv2.warpAffine(image, M, (new_w, new_h), flags=cv2.INTER_CUBIC, borderValue=(255, 255, 255))

def analyze_layout_simple(page):
    """Simple layout analysis using pdfplumber objects."""
    segments = []
    
    # Get all text objects
    chars = page.chars
    if chars:
        # Group characters into text blocks
        text_blocks = []
        current_block = []
        
        for char in chars:
            if current_block and (
                abs(char['y0'] - current_block[-1]['y0']) > 5 or  # Different line
                abs(char['x0'] - current_block[-1]['x1']) > 10    # Gap in text
            ):
                if current_block:
                    text_blocks.append(current_block)
                current_block = [char]
            else:
                current_block.append(char)
        
        if current_block:
            text_blocks.append(current_block)
        
        # Analyze each text block
        for block in text_blocks:
            if not block:
                continue
                
            # Calculate bounding box
            x0 = min(char['x0'] for char in block)
            y0 = min(char['y0'] for char in block)
            x1 = max(char['x1'] for char in block)
            y1 = max(char['y1'] for char in block)
            
            # Convert to [x, y, w, h] format and ensure float types
            x, y, w, h = float(x0), float(y0), float(x1 - x0), float(y1 - y0)
            
            # Simple classification based on text properties
            text_content = ''.join(char.get('text', '') for char in block)
            avg_size = sum(char.get('size', 12) for char in block) / len(block)
            
            # Classification logic
            if avg_size > 16:  # Large text likely to be title
                class_id = 2  # Title
            elif any(char in text_content for char in ['•', '-', '1.', '2.', '3.']):
                class_id = 3  # List
            else:
                class_id = 1  # Text
            
            segments.append({
                "bbox": [x, y, w, h],
                "class": class_id,
                "confidence": 0.8
            })
    
    # Detect tables
    tables = page.find_tables()
    for table in tables:
        if table.bbox:
            x0, y0, x1, y1 = table.bbox
            x, y, w, h = float(x0), float(y0), float(x1 - x0), float(y1 - y0)
            segments.append({
                "bbox": [x, y, w, h],
                "class": 4,  # Table
                "confidence": 0.9
            })
    
    # Detect figures (images and drawings)
    # This is a simplified approach - in practice you'd need more sophisticated detection
    images = page.images
    for img in images:
        x0, y0, x1, y1 = img['x0'], img['y0'], img['x1'], img['y1']
        x, y, w, h = float(x0), float(y0), float(x1 - x0), float(y1 - y0)
        segments.append({
            "bbox": [x, y, w, h],
            "class": 5,  # Figure
            "confidence": 0.7
        })
    
    return segments


@app.post("/mathpix-ocr/")
async def mathpix_ocr(file: UploadFile = File(...)):
    """
    Extract text and mathematical content from images using Mathpix OCR API.
    Supports image files (PNG, JPG, JPEG, PDF pages as images).
    Returns structured text with LaTeX for mathematical expressions.
    """
    try:
        # Check if Mathpix credentials are configured
        mathpix_app_id = os.getenv('MATHPIX_APP_ID')
        mathpix_app_key = os.getenv('MATHPIX_APP_KEY')
        
        if not mathpix_app_id or not mathpix_app_key:
            raise HTTPException(
                status_code=500, 
                detail="Mathpix API credentials not configured. Please set MATHPIX_APP_ID and MATHPIX_APP_KEY environment variables."
            )
        
        # Read file contents
        contents = await file.read()
        
        # Convert to base64 for Mathpix API
        image_base64 = base64.b64encode(contents).decode('utf-8')
        
        # Determine content type
        content_type = file.content_type or "image/jpeg"
        if file.filename:
            if file.filename.lower().endswith('.png'):
                content_type = "image/png"
            elif file.filename.lower().endswith(('.jpg', '.jpeg')):
                content_type = "image/jpeg"
            elif file.filename.lower().endswith('.pdf'):
                content_type = "application/pdf"
        
        # Prepare Mathpix API request
        mathpix_url = "https://api.mathpix.com/v3/text"
        
        headers = {
            "app_id": mathpix_app_id,
            "app_key": mathpix_app_key,
            "Content-Type": "application/json"
        }
        
        # Mathpix API payload
        payload = {
            "src": f"data:{content_type};base64,{image_base64}",
            "formats": ["text", "latex_styled", "html"],
            "data_options": {
                "include_asciimath": True,
                "include_latex": True
            }
        }
        
        # Make request to Mathpix API
        response = requests.post(mathpix_url, headers=headers, json=payload)
        
        if response.status_code != 200:
            raise HTTPException(
                status_code=response.status_code,
                detail=f"Mathpix API error: {response.text}"
            )
        
        mathpix_result = response.json()
        
        # Process and format the response
        result = {
            "filename": file.filename,
            "text": mathpix_result.get("text", ""),
            "latex_styled": mathpix_result.get("latex_styled", ""),
            "html": mathpix_result.get("html", ""),
            "confidence": mathpix_result.get("confidence", 0),
            "confidence_rate": mathpix_result.get("confidence_rate", 0),
            "is_printed": mathpix_result.get("is_printed", None),
            "is_handwritten": mathpix_result.get("is_handwritten", None),
            "auto_rotate_confidence": mathpix_result.get("auto_rotate_confidence", 0),
            "auto_rotate_degrees": mathpix_result.get("auto_rotate_degrees", 0)
        }
        
        # Add error information if present
        if "error" in mathpix_result:
            result["error"] = mathpix_result["error"]
        
        # Add detection data if present
        if "detection_list" in mathpix_result:
            result["detection_list"] = mathpix_result["detection_list"]
        
        return result
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing image: {str(e)}")


@app.post("/draw-bounding-boxes/")
async def draw_bounding_boxes(
    file: UploadFile = File(...),
    annotations_json: str = Form(...)
):
    """
    Draw bounding boxes on an image based on provided JSON annotations.
    
    Expected JSON format:
    {
        "file_name": "doc_00000.png",
        "annotations": [
            {
                "bbox": [x, y, w, h],
                "category_id": 1,
                "category_name": ""
            }
        ]
    }
    
    Classes: {0:"Background", 1:"Text", 2:"Title", 3:"List", 4:"Table", 5:"Figure"}
    Returns the image with drawn bounding boxes as PNG.
    """
    try:
        # Parse annotations JSON
        try:
            annotations_data = json.loads(annotations_json)
        except json.JSONDecodeError as e:
            raise HTTPException(status_code=400, detail=f"Invalid JSON format: {str(e)}")
        
        # Validate required fields
        if "annotations" not in annotations_data:
            raise HTTPException(status_code=400, detail="Missing 'annotations' field in JSON")
        
        # Read and open image
        contents = await file.read()
        image = Image.open(io.BytesIO(contents))
        
        # Convert to RGB if necessary (for consistent color handling)
        if image.mode != 'RGB':
            image = image.convert('RGB')
        
        # Create drawing object
        draw = ImageDraw.Draw(image)
        
        # Define moderately saturated colors for better visibility
        class_colors = {
            0: (180, 180, 180, 60),   # Background - Medium Gray
            1: (255, 140, 140, 70),   # Text - Medium Pink
            2: (120, 220, 120, 70),   # Title - Medium Green
            3: (140, 190, 255, 70),   # List - Medium Blue
            4: (255, 230, 140, 70),   # Table - Medium Yellow
            5: (200, 140, 200, 70),   # Figure - Medium Purple
        }
        
        class_names = {
            0: "Background",
            1: "Text", 
            2: "Title",
            3: "List",
            4: "Table",
            5: "Figure"
        }
        
        # Try to load a font (fallback to default if not available)
        try:
            font = ImageFont.truetype("Arial.ttf", 12)
        except:
            try:
                font = ImageFont.truetype("/System/Library/Fonts/Arial.ttf", 12)
            except:
                font = ImageFont.load_default()
        
        # Draw bounding boxes (without individual labels)
        for annotation in annotations_data["annotations"]:
            if "bbox" not in annotation or "category_id" not in annotation:
                continue
            
            bbox = annotation["bbox"]
            category_id = annotation["category_id"]
            
            # Validate bbox format [x, y, w, h]
            if len(bbox) != 4:
                continue
            
            x, y, w, h = bbox
            
            # Convert to corner coordinates
            x1, y1 = x, y
            x2, y2 = x + w, y + h
            
            # Get color for this class
            color = class_colors.get(category_id, (200, 200, 200, 60))  # Default to medium gray
            
            # Create darker border color
            border_color = tuple(max(0, min(255, int(c * 0.6))) for c in color[:3])
            
            # Draw rectangle with transparency
            overlay = Image.new('RGBA', image.size, (255, 255, 255, 0))
            overlay_draw = ImageDraw.Draw(overlay)
            
            # Draw filled rectangle on overlay
            overlay_draw.rectangle([x1, y1, x2, y2], fill=color)
            
            # Composite overlay with main image
            image = Image.alpha_composite(image.convert('RGBA'), overlay).convert('RGB')
            draw = ImageDraw.Draw(image)
            
            # Draw border
            draw.rectangle([x1, y1, x2, y2], outline=border_color, width=1)
        
        # Add legend at the bottom
        legend_height = 80
        legend_y_start = image.height
        
        # Create new image with space for legend
        new_height = image.height + legend_height
        new_image = Image.new('RGB', (image.width, new_height), (255, 255, 255))
        new_image.paste(image, (0, 0))
        
        # Draw on the new image
        draw = ImageDraw.Draw(new_image)
        
        # Draw legend items
        legend_item_width = 100
        legend_item_height = 20
        start_x = 20
        start_y = legend_y_start + 15
        
        # Get unique categories from annotations
        used_categories = set()
        for annotation in annotations_data["annotations"]:
            if "category_id" in annotation:
                used_categories.add(annotation["category_id"])
        
        # Sort categories for consistent order
        sorted_categories = sorted(used_categories)
        
        # Draw legend items in rows
        items_per_row = max(1, image.width // legend_item_width)
        
        for i, category_id in enumerate(sorted_categories):
            row = i // items_per_row
            col = i % items_per_row
            
            x = start_x + (col * legend_item_width)
            y = start_y + (row * 25)
            
            # Get color and name
            color = class_colors.get(category_id, (200, 200, 200, 60))
            class_name = class_names.get(category_id, f"Class_{category_id}")
            border_color = tuple(max(0, min(255, int(c * 0.6))) for c in color[:3])
            
            # Draw color box
            box_size = 15
            box_x1, box_y1 = x, y
            box_x2, box_y2 = x + box_size, y + box_size
            
            # Draw filled box with same transparency effect
            legend_overlay = Image.new('RGBA', new_image.size, (255, 255, 255, 0))
            legend_overlay_draw = ImageDraw.Draw(legend_overlay)
            legend_overlay_draw.rectangle([box_x1, box_y1, box_x2, box_y2], fill=color)
            
            new_image = Image.alpha_composite(new_image.convert('RGBA'), legend_overlay).convert('RGB')
            draw = ImageDraw.Draw(new_image)
            
            # Draw border
            draw.rectangle([box_x1, box_y1, box_x2, box_y2], outline=border_color, width=1)
            
            # Draw text label
            text_x = x + box_size + 8
            text_y = y + 1
            draw.text((text_x, text_y), class_name, fill=(0, 0, 0), font=font)
        
        # Update the image reference
        image = new_image
        
        # Convert image to bytes
        img_byte_arr = io.BytesIO()
        image.save(img_byte_arr, format='PNG')
        img_byte_arr.seek(0)
        
        # Return image as streaming response
        return StreamingResponse(
            io.BytesIO(img_byte_arr.getvalue()),
            media_type="image/png",
            headers={"Content-Disposition": f"attachment; filename=annotated_{file.filename}"}
        )
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing image: {str(e)}")


@app.post("/analyze-image/")
async def analyze_image_to_json(file: UploadFile = File(...)):
    """
    Analyze an image and return JSON annotations with bounding boxes and class predictions.
    
    This endpoint performs document layout analysis on an uploaded image and returns
    bounding boxes with class predictions in the format:
    {
        "file_name": "image.png",
        "annotations": [
            {
                "bbox": [x, y, w, h],
                "category_id": 1,
                "category_name": ""
            }
        ],
        "corruption": {
            "type": "none",
            "severity": 0
        }
    }
    
    Classes: {0:"Background", 1:"Text", 2:"Title", 3:"List", 4:"Table", 5:"Figure"}
    """
    try:
        # Read and process the image
        contents = await file.read()
        
        # For PDF files, use the existing PDF analysis logic
        if file.filename and file.filename.lower().endswith('.pdf'):
            return await analyze_pdf_to_json(contents, file.filename)
        
        # For image files, perform image-based analysis
        image = Image.open(io.BytesIO(contents))
        
        # Convert to RGB if necessary
        if image.mode != 'RGB':
            image = image.convert('RGB')
        
        # Perform layout analysis
        annotations = analyze_image_layout(image)
        
        # Format the response
        result = {
            "file_name": file.filename or "uploaded_image",
            "annotations": annotations,
            "corruption": {
                "type": "none",
                "severity": 0
            }
        }
        
        return result
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error analyzing image: {str(e)}")


async def analyze_pdf_to_json(contents: bytes, filename: str):
    """Helper function to analyze PDF files using existing pdfplumber logic."""
    try:
        all_annotations = []
        
        with pdfplumber.open(io.BytesIO(contents)) as pdf:
            for page_num, page in enumerate(pdf.pages):
                # Use existing layout analysis
                segments = analyze_layout_simple(page)
                
                # Convert segments to the required format
                for segment in segments:
                    if segment.get('class') == 0:  # Skip background segments
                        continue
                    
                    bbox = segment['bbox']  # Already in [x, y, w, h] format
                    
                    annotation = {
                        "bbox": [float(coord) for coord in bbox],
                        "category_id": int(segment['class']),
                        "category_name": ""
                    }
                    all_annotations.append(annotation)
        
        return {
            "file_name": filename,
            "annotations": all_annotations,
            "corruption": {
                "type": "none",
                "severity": 0
            }
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error analyzing PDF: {str(e)}")


def analyze_image_layout(image: Image.Image):
    """
    Detect text regions and return bounding boxes with coordinates.
    Focus on identifying text blocks and paragraphs with accurate bounding boxes.
    """
    annotations = []
    width, height = image.size
    
    # Convert PIL image to numpy array
    img_array = np.array(image)
    gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
    
    try:
        # Method 1: Use OCR to detect text regions
        # PSM 6: Assume a single uniform block of text (better for paragraphs)
        ocr_data = pytesseract.image_to_data(gray, output_type=pytesseract.Output.DICT, config='--psm 6')
        
        # Get word-level bounding boxes
        word_boxes = []
        n_boxes = len(ocr_data['level'])
        
        for i in range(n_boxes):
            level = ocr_data['level'][i]
            confidence = int(ocr_data['conf'][i])
            text = ocr_data['text'][i].strip()
            
            # Only process word level (level 5) with decent confidence
            if level == 5 and confidence > 30 and text:
                x = ocr_data['left'][i]
                y = ocr_data['top'][i]
                w = ocr_data['width'][i]
                h = ocr_data['height'][i]
                
                if w > 5 and h > 5:  # Filter tiny boxes
                    word_boxes.append({
                        'x': x, 'y': y, 'w': w, 'h': h,
                        'text': text, 'confidence': confidence
                    })
        
        # Group words into text blocks/paragraphs
        text_blocks = group_words_into_blocks(word_boxes)
        
        # Convert to annotations
        for block in text_blocks:
            # Simple classification: most are text, some are titles
            category_id = classify_text_block(block, width, height)
            
            annotation = {
                "bbox": [float(block['x']), float(block['y']), float(block['w']), float(block['h'])],
                "category_id": int(category_id),
                "category_name": ""
            }
            annotations.append(annotation)
    
    except Exception as e:
        print(f"OCR Error: {e}")
        # Fallback to basic computer vision method
        try:
            annotations = fallback_cv_detection(gray, width, height)
        except Exception as cv_error:
            print(f"CV Fallback Error: {cv_error}")
    
    return annotations


def group_words_into_blocks(word_boxes):
    """
    Group individual words into text blocks/paragraphs based on proximity.
    Returns bounding boxes around coherent text regions.
    """
    if not word_boxes:
        return []
    
    # Sort words by position (top to bottom, left to right)
    sorted_words = sorted(word_boxes, key=lambda w: (w['y'], w['x']))
    
    blocks = []
    used = set()
    
    for i, word in enumerate(sorted_words):
        if i in used:
            continue
            
        # Start a new block with this word
        block_words = [word]
        used.add(i)
        
        # Find nearby words to add to this block
        current_block_expanded = True
        while current_block_expanded:
            current_block_expanded = False
            
            # Get current block boundaries
            min_x = min(w['x'] for w in block_words)
            max_x = max(w['x'] + w['w'] for w in block_words)
            min_y = min(w['y'] for w in block_words)
            max_y = max(w['y'] + w['h'] for w in block_words)
            
            # Look for words to add to this block
            for j, other_word in enumerate(sorted_words):
                if j in used:
                    continue
                
                ox, oy, ow, oh = other_word['x'], other_word['y'], other_word['w'], other_word['h']
                
                # Check if this word should be part of the current block
                # Horizontal proximity (same line or nearby)
                vertical_overlap = not (oy > max_y + 15 or oy + oh < min_y - 15)
                horizontal_close = ox <= max_x + 20 and ox + ow >= min_x - 20
                
                if vertical_overlap and horizontal_close:
                    block_words.append(other_word)
                    used.add(j)
                    current_block_expanded = True
        
        # Create bounding box for this block
        if block_words:
            min_x = min(w['x'] for w in block_words)
            max_x = max(w['x'] + w['w'] for w in block_words)
            min_y = min(w['y'] for w in block_words)
            max_y = max(w['y'] + w['h'] for w in block_words)
            
            # Combine text
            combined_text = ' '.join(w['text'] for w in sorted(block_words, key=lambda w: (w['y'], w['x'])))
            
            block = {
                'x': min_x,
                'y': min_y,
                'w': max_x - min_x,
                'h': max_y - min_y,
                'text': combined_text,
                'word_count': len(block_words)
            }
            blocks.append(block)
    
    return blocks


def classify_text_block(block, img_width, img_height):
    """
    Simple classification for text blocks.
    Most blocks are text (1), only clear titles are (2).
    """
    rel_y = block['y'] / img_height
    rel_h = block['h'] / img_height
    rel_w = block['w'] / img_width
    
    # Conservative title detection
    if (
        # Large text near top
        (rel_y < 0.2 and rel_h > 0.03 and rel_w > 0.6) or
        # Short text that looks like a title
        (block['word_count'] <= 8 and rel_h > 0.02 and rel_y < 0.5)
    ):
        return 2  # Title
    
    return 1  # Text


def fallback_cv_detection(gray, width, height):
    """
    Fallback computer vision method for text detection when OCR fails.
    """
    annotations = []
    
    try:
        # Apply threshold to get binary image
        _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        
        # Find contours
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        # Filter and group contours
        valid_contours = []
        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            
            # Filter reasonable sized regions
            if 20 < w < width * 0.8 and 10 < h < height * 0.5:
                valid_contours.append((x, y, w, h))
        
        # Simple grouping of nearby contours
        grouped_regions = []
        used = set()
        
        for i, (x, y, w, h) in enumerate(valid_contours):
            if i in used:
                continue
                
            # Start new group
            group = [(x, y, w, h)]
            used.add(i)
            
            # Find nearby contours
            for j, (ox, oy, ow, oh) in enumerate(valid_contours):
                if j in used:
                    continue
                
                # Check proximity
                if (abs(oy - y) < 30 and 
                    not (ox > x + w + 20 or x > ox + ow + 20)):
                    group.append((ox, oy, ow, oh))
                    used.add(j)
            
            # Create bounding box for group
            if group:
                min_x = min(g[0] for g in group)
                min_y = min(g[1] for g in group)
                max_x = max(g[0] + g[2] for g in group)
                max_y = max(g[1] + g[3] for g in group)
                
                grouped_regions.append({
                    'x': min_x, 'y': min_y,
                    'w': max_x - min_x, 'h': max_y - min_y
                })
        
        # Convert to annotations
        for region in grouped_regions:
            annotation = {
                "bbox": [float(region['x']), float(region['y']), 
                        float(region['w']), float(region['h'])],
                "category_id": 1,  # Default to text
                "category_name": ""
            }
            annotations.append(annotation)
    
    except Exception as e:
        print(f"Fallback CV detection error: {e}")
    
    return annotations

