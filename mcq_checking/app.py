from flask import Flask, render_template, request, url_for
import os
from werkzeug.utils import secure_filename
from ultralytics import YOLO
from pdf2image import convert_from_path
import cv2
import pytesseract
import re
import math
import string

# --- CONFIGURATION ---
UPLOAD_FOLDER = 'static/uploads'
OUTPUT_FOLDER = 'static/outputs'
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'pdf'}

# --- SETUP ---
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['OUTPUT_FOLDER'] = OUTPUT_FOLDER

print("Loading YOLO model...")
# Load your trained YOLOv8 model
model = YOLO("yolov8/models/utils/bestJuthiOCR.pt")
print("YOLO model loaded.")

def allowed_file(filename):
    """Checks if the uploaded file has an allowed extension."""
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def parse_option(text):
    """Parses an option line to separate the letter (e.g., 'A') from the text."""
    match = re.match(r'^\s*\(?([A-Z])\)?\.?\s*(.*)', text)
    if match:
        return match.groups()
    return "N/A", text

def process_and_extract(image_path, output_folder):
    """
    Processes a single image to detect ticks, extract text, and create a structured summary.
    Draws bounding boxes for ticks (blue), confidence scores, and associated text (green).
    """
    image = cv2.imread(image_path)
    if image is None:
        print(f"Error: Could not read image at {image_path}")
        return None
        
    # Perform object detection
    results = model(image)

    # Store detected tick boxes along with their confidence scores
    tick_boxes_with_conf = []
    for r in results:
        for box in r.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            confidence = float(box.conf[0])
            tick_boxes_with_conf.append({'box': [x1, y1, x2, y2], 'conf': confidence})

    # --- OCR Processing to find all text lines and individual word boxes ---
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    custom_config = r'--oem 3 --psm 4'
    ocr_data = pytesseract.image_to_data(thresh, config=custom_config, output_type=pytesseract.Output.DICT)

    all_lines = {}
    word_boxes = []
    for i in range(len(ocr_data['level'])):
        # We are interested in words (level 5)
        if int(ocr_data['conf'][i]) > 30:
            x, y, w, h = ocr_data['left'][i], ocr_data['top'][i], ocr_data['width'][i], ocr_data['height'][i]
            word_boxes.append((x, y, x + w, y + h)) # Store word coordinates

            line_key = (ocr_data['block_num'][i], ocr_data['par_num'][i], ocr_data['line_num'][i])
            if line_key not in all_lines:
                all_lines[line_key] = {'text': [], 'box': [x, y, x + w, y + h]}
            else:
                line_box = all_lines[line_key]['box']
                line_box[0] = min(line_box[0], x)
                line_box[1] = min(line_box[1], y)
                line_box[2] = max(line_box[2], x + w)
                line_box[3] = max(line_box[3], y + h)
            all_lines[line_key]['text'].append(ocr_data['text'][i])

    lines_with_boxes = []
    for key in sorted(all_lines.keys()):
        line_data = all_lines[key]
        full_text = ' '.join(line_data['text']).strip()
        if full_text:
            lines_with_boxes.append({'text': full_text, 'box': line_data['box']})

    # --- Associate Ticks with Text Lines (Stable Logic) ---
    identified_ticked_lines = []
    available_lines = list(lines_with_boxes)

    for tick_info in tick_boxes_with_conf:
        t_box = tick_info['box']
        tick_center_y = t_box[1] + (t_box[3] - t_box[1]) / 2
        
        closest_line = None
        min_dist = float('inf')
        
        for line in available_lines:
            line_center_y = line['box'][1] + (line['box'][3] - line['box'][1]) / 2
            dist = abs(tick_center_y - line_center_y)
            
            if dist < min_dist:
                min_dist = dist
                closest_line = line
                
        if closest_line:
            if not any(d['text'] == closest_line['text'] for d in identified_ticked_lines):
                 identified_ticked_lines.append(closest_line)


    # Draw green boxes for all identified ticked lines
    for line in identified_ticked_lines:
        l_box = line['box']
        cv2.rectangle(image, (l_box[0], l_box[1]), (l_box[2], l_box[3]), (0, 255, 0), 2)


    # --- Structure the final summary (Using question boundaries) ---
    question_lines = [line for line in lines_with_boxes if re.match(r'^\d+\.\s', line['text'])]
    
    question_blocks = []
    for i, q_line in enumerate(question_lines):
        question_text = q_line['text']
        start_y = q_line['box'][1]
        end_y = question_lines[i + 1]['box'][1] if i + 1 < len(question_lines) else image.shape[0]
        
        block = {"question": question_text, "student_ticked": []}
        
        for ticked_line in identified_ticked_lines:
            ticked_center_y = ticked_line['box'][1] + (ticked_line['box'][3] - ticked_line['box'][1]) / 2
            if start_y <= ticked_center_y < end_y:
                letter, text = parse_option(ticked_line['text'])

                # Clean the text thoroughly
                cleaned_text = text.strip()
                cleaned_text = cleaned_text.translate(str.maketrans('', '', string.punctuation))  # Remove punctuation
                cleaned_text = re.sub(r'\s+', ' ', cleaned_text)  # Normalize spaces
                cleaned_text = re.sub(r'[^\w\s]', '', cleaned_text)  # Remove non-alphanumeric (extra check)
                cleaned_text = re.sub(r'\bwaa\b', '', cleaned_text, flags=re.IGNORECASE)
                cleaned_text = cleaned_text.strip()
                if cleaned_text and not any(d['text'] == cleaned_text for d in block['student_ticked']):
                    block['student_ticked'].append({"option": letter, "text": cleaned_text})

        question_blocks.append(block)
    
    structured_summary = question_blocks

    # --- Draw Final Bounding Boxes (v2.2 - Thinner & Flexible Blue Box) ---
    for tick_info in tick_boxes_with_conf:
        x1, y1, x2, y2 = tick_info['box']
        conf = tick_info['conf']
        
        # Create adjustable copies of the coordinates
        adj_x1, adj_y1, adj_x2, adj_y2 = x1, y1, x2, y2

        # --- Flexible Box Adjustment ---
        margin = 2 # A thinner margin
        for w_box in word_boxes:
            wx1, wy1, wx2, wy2 = w_box
            # Check for intersection
            if not (adj_x2 < wx1 or adj_x1 > wx2 or adj_y2 < wy1 or adj_y1 > wy2):
                 # It intersects, now adjust the blue box
                 if adj_x2 > wx1 and adj_x2 < wx2: adj_x2 = wx1 - margin
                 if adj_x1 < wx2 and adj_x1 > wx1: adj_x1 = wx2 + margin
                 if adj_y2 > wy1 and adj_y2 < wy2: adj_y2 = wy1 - margin
                 if adj_y1 < wy2 and adj_y1 > wy1: adj_y1 = wy2 + margin

        # Draw the adjusted blue box with a thinner line
        cv2.rectangle(image, (adj_x1, adj_y1), (adj_x2, adj_y2), (255, 0, 0), 1)
        
        # Prepare and draw the confidence score next to the *adjusted* box
        label = f"{conf:.2f}"
        text_position = (adj_x2 + 5, adj_y1 + 15)
        cv2.putText(image, label, text_position, cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)

    # Save the final processed image
    image_name = os.path.basename(image_path)
    save_path = os.path.join(output_folder, image_name)
    cv2.imwrite(save_path, image)

    return {
        'image_url': url_for('static', filename=f'outputs/{image_name}'),
        'structured_summary': structured_summary
    }

def pdf_to_images(pdf_path, output_folder):
    """Converts a PDF file into a series of JPG images."""
    pages = convert_from_path(pdf_path, dpi=300)
    image_paths = []
    for i, page in enumerate(pages):
        img_path = os.path.join(output_folder, f"page_{i+1}.jpg")
        page.save(img_path, 'JPEG')
        image_paths.append(img_path)
    return image_paths

@app.route('/', methods=['GET', 'POST'])
def index():
    """Main route for the Flask application."""
    detection_results = []
    if request.method == 'POST':
        file = request.files.get('image')
        if file and allowed_file(file.filename):
            filename = secure_filename(file.filename)
            upload_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(upload_path)
            
            ext = filename.rsplit('.', 1)[1].lower()
            if ext == 'pdf':
                image_paths = pdf_to_images(upload_path, app.config['OUTPUT_FOLDER'])
                for img_path in image_paths:
                    result = process_and_extract(img_path, app.config['OUTPUT_FOLDER'])
                    if result:
                        detection_results.append(result)
            else:
                result = process_and_extract(upload_path, app.config['OUTPUT_FOLDER'])
                if result:
                    detection_results.append(result)
                    
    return render_template('index.html', all_results=detection_results)

if __name__ == '__main__':
    app.run(debug=True)
