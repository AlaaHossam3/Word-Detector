import os
import time
from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageDraw, ImageFont
from ultralytics import YOLO

st.set_page_config(page_title='Word Detector', page_icon='⚡', layout='wide')
st.markdown("""
<style>
.stApp {
    background-color: #f8fafc;
    background-image:
        linear-gradient(to right, rgba(15, 23, 42, 0.04) 1px, transparent 1px),
        linear-gradient(to bottom, rgba(15, 23, 42, 0.04) 1px, transparent 1px);
    background-size: 28px 28px;
    color: #0f172a;
}
[data-testid="stHeader"] {background-color: transparent;}
[data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"] {display: none;}
.block-container {max-width: 1120px; padding-top: 2rem; padding-bottom: 3rem;}

.hero {
    background-color: #0f172a;
    color: #f8fafc;
    border-radius: 24px;
    padding: 36px 40px;
    margin-bottom: 24px;
    border: 3px solid #0f172a;
    border-left: 10px solid #38bdf8;
    box-shadow: 8px 8px 0 #38bdf8;
}
.hero h1 {
    color: #ffffff !important;
    font-size: clamp(2.2rem, 5vw, 3.4rem);
    margin: 6px 0 10px;
    padding: 0;
    letter-spacing: -1.5px;
}
.hero p {color: #cbd5e1; margin: 0; font-size: 1.08rem; font-weight: 500;}
.eyebrow {
    display: inline-block;
    background-color: #facc15;
    color: #0f172a;
    font-size: .74rem;
    letter-spacing: 2px;
    font-weight: 900;
    padding: 4px 12px;
    border-radius: 999px;
    text-transform: uppercase;
}

.guide {
    background-color: #ffffff;
    border: 2.5px solid #0f172a;
    border-radius: 20px;
    padding: 24px 28px;
    margin: 18px 0;
    box-shadow: 6px 6px 0 #0f172a;
}
.guide h3 {margin: 0 0 8px; padding: 0; color: #0f172a !important; font-weight: 800;}
.guide p {margin: 0 0 14px; color: #334155;}
.example {
    display: inline-block;
    background-color: #ffffff;
    border: 2px solid #0f172a;
    border-radius: 10px;
    padding: 9px 20px;
    margin: 4px 10px 4px 0;
    color: #000000;
    font-size: 1.25rem;
    font-weight: 700;
    box-shadow: 3px 3px 0 #facc15;
}

[data-testid="stMetric"] {
    background-color: #ffffff;
    border: 2.5px solid #0f172a;
    border-radius: 18px;
    padding: 18px;
    box-shadow: 5px 5px 0 #a855f7;
}
[data-testid="stMetricValue"] {color: #0f172a !important; font-weight: 900;}
[data-testid="stMetricLabel"] p, .stApp h2, .stApp h3, .stApp label {color: #0f172a !important;}

[data-testid="stFileUploaderDropzone"] {
    background-color: #ffffff;
    border: 2.5px dashed #0284c7;
    border-radius: 20px;
    color: #0f172a;
    box-shadow: 5px 5px 0 #bae6fd;
}
[data-testid="stFileUploaderDropzone"] * {color: #0f172a;}

.stTextArea textarea {
    background-color: #ffffff !important;
    color: #0f172a !important;
    border: 2.5px solid #0f172a !important;
    border-radius: 14px;
    font-size: 1.25rem;
    font-weight: 600;
    box-shadow: 4px 4px 0 #38bdf8;
}

.stDownloadButton button {
    background-color: #0f172a;
    color: #ffffff !important;
    border: 2px solid #0f172a;
    border-radius: 12px;
    font-weight: 700;
    padding: 0.55rem 1.3rem;
    box-shadow: 4px 4px 0 #10b981;
}
.stDownloadButton button:hover {
    background-color: #1e293b;
}

[data-testid="stCaptionContainer"] {color: #475569; font-weight: 600;}
.footer {
    text-align: center;
    color: #334155;
    font-size: .88rem;
    font-weight: 700;
    margin-top: 40px;
    padding: 20px;
    border-top: 2px solid #cbd5e1;
}
</style>
<div class="hero">
    <div class="eyebrow">AI VISION · CHARACTER RECOGNITION</div>
    <h1>⚡ Word Detector</h1>
    <p>Snap, upload, and turn pixels into words with crisp character-level detection.</p>
</div>
""", unsafe_allow_html=True)

PUNCT = {'apostrophes':"'", 'closeparen':')','closesquare':']','colon':':','comma':',','dot':'.','exclamation':'!','openparen':'(','opensquare':'[','question':'?','semicolon':';','slash':'/','-':'-'}

def char(name):
    if name.endswith('_U'): return name[:-2].upper()
    if name.endswith('_L'): return name[:-2].lower()
    return PUNCT.get(name, name)

def reconstruct_text(boxes, ids, names, infer_spaces=True, line_factor=0.6, space_factor=0.28):
    """Group horizontal text lines, then sort characters within each line."""
    if len(boxes) == 0:
        return '', [], {}
    centers = (boxes[:, :2] + boxes[:, 2:]) / 2
    heights = np.maximum(boxes[:, 3] - boxes[:, 1], 1)
    widths = np.maximum(boxes[:, 2] - boxes[:, 0], 1)
    threshold = max(1.0, float(np.median(heights)) * line_factor)
    lines = []
    for i in np.argsort(centers[:, 1]):
        distances = [abs(centers[i, 1] - np.median(centers[line, 1])) for line in lines]
        if distances and min(distances) <= threshold:
            lines[int(np.argmin(distances))].append(int(i))
        else:
            lines.append([int(i)])
    lines.sort(key=lambda line: np.median(centers[line, 1]))
    texts, order, line_numbers = [], [], {}
    for number, line in enumerate(lines, 1):
        line.sort(key=lambda i: centers[i, 0])
        typical_width = float(np.median(widths[line]))
        gaps = [float(boxes[b, 0] - boxes[a, 2]) for a, b in zip(line, line[1:])]
        baseline = max(0.0, float(np.median(sorted(gaps)[:max(1, (len(gaps)+1)//2)]))) if gaps else 0.0
        space_threshold = max(1.0, baseline + space_factor * typical_width)
        parts = []
        for j, i in enumerate(line):
            if infer_spaces and j and gaps[j-1] > space_threshold:
                parts.append(' ')
            parts.append(char(names[int(ids[i])]))
            order.append(i)
            line_numbers[i] = number
        texts.append(''.join(parts))
    return '\n'.join(texts), order, line_numbers

@st.cache_resource
def load_model(path):
    return YOLO(path)

# Fixed inference defaults; no user-facing settings.
conf = 0.25
show_labels = True
show_conf = False
infer_spaces = True
line_factor = 0.6
space_factor = 0.28

st.markdown("""
<div class="guide"><h3>01 · Prepare your image</h3>
<p>Upload an image containing <strong>1–3 words on a white background</strong>. Use clear, dark printed English text, preferably horizontal and tightly cropped.</p>
<span class="example">Hello</span><span class="example">Good Morning</span>
<p style="margin-top:12px;margin-bottom:0;font-size:.88rem">Examples of suitable inputs · Avoid busy backgrounds, handwriting, and full-page documents.</p></div>
""", unsafe_allow_html=True)

uploaded = st.file_uploader('02 · Upload your image', type=['png', 'jpg', 'jpeg', 'webp'])
model_path = os.environ.get('OCR_MODEL_PATH', str(Path(__file__).with_name('best.pt')))

if not Path(model_path).is_file():
    st.warning('Model weights are missing. Place your trained best1.pt next to app.py, then restart the app.')

if uploaded is not None:
    try:
        original = Image.open(uploaded).convert('RGB')
        if original.width * original.height > 25_000_000:
            st.error('Please upload an image smaller than 25 megapixels.')
        elif Path(model_path).is_file():
            with st.spinner('Detecting words and characters…'):
                model = load_model(model_path)
                start = time.perf_counter()
                result = model.predict(original, imgsz=640, conf=conf, verbose=False)[0]
                elapsed = (time.perf_counter() - start) * 1000
                boxes = result.boxes.xyxy.cpu().numpy()
                ids = result.boxes.cls.cpu().numpy().astype(int)
                scores = result.boxes.conf.cpu().numpy()
                text, order, line_numbers = reconstruct_text(boxes, ids, model.names, infer_spaces, line_factor, space_factor)

            # Enlarge before drawing to keep annotations readable on tiny source images.
            scale = min(8, max(1, 160 / original.height))
            w, h = max(1, round(original.width * scale)), max(1, round(original.height * scale))
            annotated = original.resize((w, h), Image.Resampling.BICUBIC)
            draw = ImageDraw.Draw(annotated)
            try:
                font = ImageFont.truetype('DejaVuSans.ttf', max(10, min(18, h // 10)))
            except OSError:
                font = ImageFont.load_default()

            # High-contrast bounding box palette
            colors = ['#EF4444', '#F59E0B', '#10B981', '#0284C7', '#8B5CF6']
            rows = []
            for rank, i in enumerate(order, 1):
                x1, y1, x2, y2 = boxes[i] * scale
                c = colors[int(ids[i]) % len(colors)]
                symbol = char(model.names[ids[i]])
                draw.rectangle((x1, y1, x2, y2), outline=c, width=2)
                if show_labels:
                    label = symbol + (f' {scores[i]:.0%}' if show_conf else '')
                    b = draw.textbbox((0, 0), label, font=font)
                    tw, th = b[2] - b[0] + 4, b[3] - b[1] + 4
                    tx = max(0, min(x1, w - tw))
                    ty = max(0, y1 - th)
                    draw.rectangle((tx, ty, tx + tw, ty + th), fill=c)
                    draw.text((tx + 2, ty + 2 - b[1]), label, font=font, fill='white')
                rows.append({'Line': line_numbers[i], 'Position': rank, 'Character': symbol, 'Class': model.names[ids[i]], 'Confidence': f'{scores[i]:.1%}'})

            a, b = st.columns(2)
            a.image(original, caption='Original image', width='stretch')
            b.image(annotated, caption='Detected characters', width='stretch')

            st.subheader('03 · Detected words')
            edited = st.text_area('Word Detector output (editable)', value=text, key=f'ocr_{uploaded.file_id}_{conf}_{infer_spaces}_{line_factor}_{space_factor}')
            st.download_button('Download text', edited, file_name='detected_words.txt', mime='text/plain')

            if not text:
                st.info('No characters detected. Try a clearer image with dark text on a white background.')

            a, b, c = st.columns(3)
            a.metric('Detected characters', len(ids))
            b.metric('Mean confidence', f'{scores.mean():.1%}' if len(scores) else '—')
            c.metric('Detection speed', f'{elapsed:.0f} ms')

            with st.expander('Character-level breakdown'):
                st.dataframe(pd.DataFrame(rows, columns=['Line', 'Position', 'Character', 'Class', 'Confidence']), hide_index=True)
    except Exception as exc:
        st.error(f'Unable to process image: {exc}')
else:
    st.info('Upload an image above to see Word Detector in action!')

st.markdown('<div class="footer">Word Detector · Powered by YOLO11s (75 character classes)</div>', unsafe_allow_html=True)