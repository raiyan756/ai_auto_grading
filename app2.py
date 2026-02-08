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
from llama_cpp import Llama
from difflib import SequenceMatcher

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
model = YOLO("yolov8/models/utils/bestJuthiOCR.pt")
print("YOLO model loaded.")

print("Loading Mistral model...")
llm_model = Llama(
    model_path="models/mistral/mistral-7b-v0.1.Q6_K.gguf",
    n_ctx=2048,
    n_threads=8,
)
print("Mistral model loaded.")

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def prompt_cleaner(question_text):
    return f"You are a math expert. Solve and give only the final answer.\n\nQuestion: {question_text.strip()}\nAnswer:"

def get_llm_answer(question_text):
    prompt = prompt_cleaner(question_text)
    response = llm_model(prompt, max_tokens=32, stop=["\n", "Answer:"])
    output = response['choices'][0]['text'].strip().lower()
    match = re.search(r'answer\s*[:\-]?\s*([A-Za-z0-9]+)', output)
    return match.group(1).strip().lower() if match else output

def parse_option(text):
    match = re.match(r'^\s*\(?([A-Z])\)?\.?\s*(.*)', text)
    if match:
        return match.groups()
    return "N/A", text

# NEW FUNCTION: Extract handwritten answers from answer sheet
def extract_handwritten_answers(image_path):
    """
    Extract answers from handwritten answer sheet in format: 1. Answer, 2. Answer, etc.
    """
    image = cv2.imread(image_path)
    if image is None:
        print(f"Error: Could not read handwritten answer sheet at {image_path}")
        return {}
    
    # Convert to grayscale and apply OCR
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    
    # Enhanced OCR configuration for handwritten text
    custom_config = r'--oem 3 --psm 6 -c tessedit_char_whitelist=0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz.,()!?-: '
    ocr_text = pytesseract.image_to_string(thresh, config=custom_config)
    
    print(f"Extracted OCR text from handwritten answers:\n{ocr_text}")
    
    # Parse answers in format "1. Answer", "2. Answer", etc.
    handwritten_answers = {}
    lines = ocr_text.split('\n')
    
    for line in lines:
        line = line.strip()
        if not line:
            continue
            
        # Match patterns like: "1. Donald Trump", "2. Answer", etc.
        patterns = [
            r'^(\d+)\.?\s+(.+)$',  # 1. Answer or 1 Answer
            r'^(\d+)\)\s+(.+)$',   # 1) Answer
            r'^(\d+):\s+(.+)$',    # 1: Answer
            r'^Question\s*(\d+)\.?\s*(.+)$',  # Question 1. Answer
            r'^Q\.?\s*(\d+)\.?\s*(.+)$',      # Q1. Answer or Q.1 Answer
        ]
        
        for pattern in patterns:
            match = re.match(pattern, line, re.IGNORECASE)
            if match:
                question_num = int(match.group(1))
                answer_text = match.group(2).strip()
                
                # Clean the answer text
                answer_text = re.sub(r'[^\w\s]', ' ', answer_text)  # Remove punctuation except spaces
                answer_text = re.sub(r'\s+', ' ', answer_text)      # Multiple spaces to single space
                answer_text = answer_text.strip().lower()
                
                if answer_text:  # Only add non-empty answers
                    handwritten_answers[question_num] = answer_text
                    print(f"Extracted handwritten answer Q{question_num}: {answer_text}")
                break
    
    return handwritten_answers

# NEW FUNCTION: Compare answers with fuzzy matching
def compare_answers_fuzzy(llm_answer, handwritten_answer, threshold=0.6):
    """
    Compare LLM answer with handwritten answer using fuzzy matching.
    Returns True if similarity is above threshold (meaning 2/3 words match approximately)
    """
    if not llm_answer or not handwritten_answer:
        return False
    
    # Normalize both answers
    llm_clean = re.sub(r'[^\w\s]', ' ', str(llm_answer).lower())
    hw_clean = re.sub(r'[^\w\s]', ' ', str(handwritten_answer).lower())
    
    llm_clean = re.sub(r'\s+', ' ', llm_clean).strip()
    hw_clean = re.sub(r'\s+', ' ', hw_clean).strip()
    
    # Method 1: Direct similarity using SequenceMatcher
    similarity = SequenceMatcher(None, llm_clean, hw_clean).ratio()
    
    # Method 2: Word-based matching for better accuracy
    llm_words = set(llm_clean.split())
    hw_words = set(hw_clean.split())
    
    if len(llm_words) == 0 and len(hw_words) == 0:
        return True
    
    if len(llm_words) == 0 or len(hw_words) == 0:
        return False
    
    # Calculate word overlap
    common_words = llm_words.intersection(hw_words)
    word_similarity = len(common_words) / max(len(llm_words), len(hw_words))
    
    # Method 3: Check if one answer contains the other
    containment_match = (llm_clean in hw_clean) or (hw_clean in llm_clean)
    
    # Combine all methods for final decision
    final_score = max(similarity, word_similarity)
    is_match = final_score >= threshold or containment_match
    
    print(f"Comparing: '{llm_clean}' vs '{hw_clean}'")
    print(f"  - Sequence similarity: {similarity:.2f}")
    print(f"  - Word similarity: {word_similarity:.2f}")
    print(f"  - Containment match: {containment_match}")
    print(f"  - Final match: {is_match}")
    
    return is_match

# ENHANCED FUNCTION: Modified process_and_extract with handwritten answer comparison
def process_and_extract_with_comparison(question_image_path, handwritten_answer_path, output_folder):
    """
    Enhanced version that compares LLM answers with handwritten answers
    """
    # First, extract handwritten answers
    handwritten_answers = extract_handwritten_answers(handwritten_answer_path)
    print(f"Found {len(handwritten_answers)} handwritten answers")
    
    # Original question processing logic
    image = cv2.imread(question_image_path)
    if image is None:
        print(f"Error: Could not read image at {question_image_path}")
        return None

    results = model(image)
    tick_boxes_with_conf = []
    for r in results:
        for box in r.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            confidence = float(box.conf[0])
            tick_boxes_with_conf.append({'box': [x1, y1, x2, y2], 'conf': confidence})

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    ocr_data = pytesseract.image_to_data(thresh, config='--oem 3 --psm 4', output_type=pytesseract.Output.DICT)

    all_lines = {}
    word_boxes = []
    for i in range(len(ocr_data['level'])):
        if int(ocr_data['conf'][i]) > 30:
            x, y, w, h = ocr_data['left'][i], ocr_data['top'][i], ocr_data['width'][i], ocr_data['height'][i]
            word_boxes.append((x, y, x + w, y + h))
            line_key = (ocr_data['block_num'][i], ocr_data['par_num'][i], ocr_data['line_num'][i])
            if line_key not in all_lines:
                all_lines[line_key] = {'text': [], 'box': [x, y, x + w, y + h]}
            else:
                box = all_lines[line_key]['box']
                box[0] = min(box[0], x)
                box[1] = min(box[1], y)
                box[2] = max(box[2], x + w)
                box[3] = max(box[3], y + h)
            all_lines[line_key]['text'].append(ocr_data['text'][i])

    lines_with_boxes = []
    for key in sorted(all_lines.keys()):
        full_text = ' '.join(all_lines[key]['text']).strip()
        if full_text:
            lines_with_boxes.append({'text': full_text, 'box': all_lines[key]['box']})

    identified_ticked_lines = []
    for tick_info in tick_boxes_with_conf:
        t_box = tick_info['box']
        tick_center_y = t_box[1] + (t_box[3] - t_box[1]) / 2
        closest_line = None
        min_dist = float('inf')
        for line in lines_with_boxes:
            line_center_y = line['box'][1] + (line['box'][3] - line['box'][1]) / 2
            dist = abs(tick_center_y - line_center_y)
            if dist < min_dist:
                min_dist = dist
                closest_line = line
        if closest_line and not any(d['text'] == closest_line['text'] for d in identified_ticked_lines):
            identified_ticked_lines.append(closest_line)

    for line in identified_ticked_lines:
        l_box = line['box']
        cv2.rectangle(image, (l_box[0], l_box[1]), (l_box[2], l_box[3]), (0, 255, 0), 2)

    question_lines = [line for line in lines_with_boxes if re.match(r'^\d+\.\s', line['text'])]
    question_blocks = []
    
    for i, q_line in enumerate(question_lines):
        question_text = q_line['text']
        start_y = q_line['box'][1]
        end_y = question_lines[i + 1]['box'][1] if i + 1 < len(question_lines) else image.shape[0]
        
        # Extract question number
        question_match = re.match(r'^(\d+)\.', question_text)
        question_number = int(question_match.group(1)) if question_match else i + 1
        
        block = {
            "question_number": question_number,
            "question": question_text, 
            "student_ticked": [], 
            "llm_answer": "", 
            "handwritten_answer": "",
            "mark": 0, 
            "correct": False,
            "comparison_details": {}
        }
        
        # Extract student's ticked options (original logic)
        for ticked_line in identified_ticked_lines:
            ticked_center_y = ticked_line['box'][1] + (ticked_line['box'][3] - ticked_line['box'][1]) / 2
            if start_y <= ticked_center_y < end_y:
                letter, text = parse_option(ticked_line['text'])
                cleaned_text = text.strip().translate(str.maketrans('', '', string.punctuation))
                cleaned_text = re.sub(r'\s+', ' ', cleaned_text)
                cleaned_text = re.sub(r'[^\w\s]', '', cleaned_text)
                cleaned_text = re.sub(r'\bwaa\b', '', cleaned_text, flags=re.IGNORECASE).strip()
                if cleaned_text and not any(d['text'] == cleaned_text for d in block['student_ticked']):
                    block['student_ticked'].append({"option": letter, "text": cleaned_text.lower()})
        
        # Get LLM answer
        llm_ans = get_llm_answer(question_text)
        block["llm_answer"] = llm_ans
        
        # Get handwritten answer for this question
        handwritten_ans = handwritten_answers.get(question_number, "")
        block["handwritten_answer"] = handwritten_ans
        
        # NEW COMPARISON LOGIC: Compare LLM answer with handwritten answer
        if handwritten_ans:
            is_correct = compare_answers_fuzzy(llm_ans, handwritten_ans, threshold=0.6)
            block["correct"] = is_correct
            block["mark"] = 1 if is_correct else 0
            block["comparison_details"] = {
                "llm_answer": llm_ans,
                "handwritten_answer": handwritten_ans,
                "match_found": is_correct
            }
        else:
            # Fallback to original logic if no handwritten answer found
            student_ans_texts = [opt['text'] for opt in block['student_ticked']]
            correct = any(llm_ans in ans or ans in llm_ans for ans in student_ans_texts)
            block["correct"] = correct
            block["mark"] = 1 if correct else 0
            block["comparison_details"] = {
                "llm_answer": llm_ans,
                "handwritten_answer": "Not found",
                "match_found": False,
                "fallback_used": True
            }
        
        question_blocks.append(block)

    # Save processed image
    image_name = os.path.basename(question_image_path)
    save_path = os.path.join(output_folder, image_name)
    cv2.imwrite(save_path, image)

    total_score = sum(b['mark'] for b in question_blocks)
    return {
        'image_url': url_for('static', filename=f'outputs/{image_name}'),
        'structured_summary': question_blocks,
        'total_score': total_score,
        'out_of': len(question_blocks),
        'handwritten_answers_found': len(handwritten_answers)
    }

def pdf_to_images(pdf_path, output_folder):
    pages = convert_from_path(pdf_path, dpi=300)
    image_paths = []
    for i, page in enumerate(pages):
        img_path = os.path.join(output_folder, f"page_{i+1}.jpg")
        page.save(img_path, 'JPEG')
        image_paths.append(img_path)
    return image_paths

@app.route('/', methods=['GET', 'POST'])
def index():
    detection_results = []
    if request.method == 'POST':
        question_file = request.files.get('question_image')  # Question paper with MCQs
        answer_file = request.files.get('answer_sheet')      # Handwritten answer sheet
        
        if question_file and answer_file and allowed_file(question_file.filename) and allowed_file(answer_file.filename):
            # Save question paper
            question_filename = secure_filename(question_file.filename)
            question_path = os.path.join(app.config['UPLOAD_FOLDER'], f"question_{question_filename}")
            question_file.save(question_path)
            
            # Save answer sheet
            answer_filename = secure_filename(answer_file.filename)
            answer_path = os.path.join(app.config['UPLOAD_FOLDER'], f"answer_{answer_filename}")
            answer_file.save(answer_path)
            
            # Process question paper (convert PDF if needed)
            question_ext = question_filename.rsplit('.', 1)[1].lower()
            if question_ext == 'pdf':
                question_image_paths = pdf_to_images(question_path, app.config['OUTPUT_FOLDER'])
            else:
                question_image_paths = [question_path]
            
            # Process answer sheet (convert PDF if needed)
            answer_ext = answer_filename.rsplit('.', 1)[1].lower()
            if answer_ext == 'pdf':
                answer_image_paths = pdf_to_images(answer_path, app.config['OUTPUT_FOLDER'])
                answer_final_path = answer_image_paths[0]  # Use first page
            else:
                answer_final_path = answer_path
            
            # Process each question paper page with handwritten answers
            for question_img_path in question_image_paths:
                result = process_and_extract_with_comparison(
                    question_img_path, 
                    answer_final_path, 
                    app.config['OUTPUT_FOLDER']
                )
                if result:
                    detection_results.append(result)
                    
    return render_template('index2.html', all_results=detection_results)

if __name__ == '__main__':
    app.run(debug=True)