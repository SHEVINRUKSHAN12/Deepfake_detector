import gradio as gr
import torch
import mimetypes
from PIL import Image
import cv2
from torchvision.models import efficientnet_b0
from torchvision import transforms

# === Load Model ===
def load_model():
    model = efficientnet_b0()
    model.classifier[1] = torch.nn.Linear(model.classifier[1].in_features, 2)
    model.load_state_dict(torch.load("models/best_model-v3.pt", map_location="cpu"))
    model.eval()
    return model

model = load_model()

# === Preprocessing ===
preprocess = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# === Inference Logic ===
def predict_file(file_obj):
    if file_obj is None:
        return "⚠️ No file selected", "", None

    path = file_obj.name
    mime, _ = mimetypes.guess_type(path)

    if mime and mime.startswith("image"):
        img = Image.open(path).convert("RGB")
        tensor = preprocess(img).unsqueeze(0)
        with torch.no_grad():
            out = model(tensor)
            probs = torch.softmax(out, dim=1)[0]
            conf, pred = torch.max(probs, dim=0)
        label = "🟢 Real" if pred.item() == 0 else "🔴 Deepfake"
        return label, f"{conf.item()*100:.2f}%", img

    elif mime and mime.startswith("video"):
        cap = cv2.VideoCapture(path)
        ret, frame = cap.read()
        cap.release()
        if not ret:
            return "❌ Error reading video", "", None
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(frame)
        tensor = preprocess(img).unsqueeze(0)
        with torch.no_grad():
            out = model(tensor)
            probs = torch.softmax(out, dim=1)[0]
            conf, pred = torch.max(probs, dim=0)
        label = "🟢 Real (1st frame)" if pred.item() == 0 else "🔴 Deepfake (1st frame)"
        return label, f"{conf.item()*100:.2f}%", img

    else:
        return "Unsupported file type", "", None

# === Gradio UI ===
APP_CSS = """
/* === Base & PC-Responsive Layout === */
:root {
    color-scheme: light;
    --page: #f6f7fc;
    --surface: #ffffff;
    --surface-soft: #f8f9fd;
    --ink: #161e2e;
    --muted: #667085;
    --line: #e5e7f2;
    --accent: #653cf5;
    --accent-2: #7c54ff;
    --accent-soft: #f1edff;
    --accent-border: #dfd6ff;
}

html, body {
    margin: 0 !important;
    padding: 0 !important;
    min-width: 320px;
    width: 100% !important;
    background:
        radial-gradient(circle at 12% 8%, rgba(124, 84, 255, 0.08), transparent 34%),
        radial-gradient(circle at 92% 94%, rgba(124, 84, 255, 0.10), transparent 36%),
        var(--page) !important;
}

body {
    color: var(--ink) !important;
    font-family: "Inter", ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif !important;
}

gradio-app {
    display: block !important;
    width: 100% !important;
    background: transparent !important;
}

.gradio-container {
    width: 100% !important;
    max-width: 1160px !important;
    min-height: 100vh;
    margin: 0 auto !important;
    padding: 24px 32px 36px !important;
    background: transparent !important;
    color: var(--ink) !important;
    box-sizing: border-box !important;
}

.gradio-container .prose,
.gradio-container .prose * {
    color: inherit;
}

/* === Topbar === */
.topbar {
    align-items: center !important;
    justify-content: space-between !important;
    margin-bottom: 22px !important;
}

.brand {
    display: flex;
    align-items: center;
    gap: 12px;
    min-height: 44px;
}

.brand-mark {
    display: grid;
    width: 42px;
    height: 42px;
    place-items: center;
    border-radius: 13px;
    background: linear-gradient(135deg, #7c4dff 0%, #5b36f2 100%);
    color: #ffffff;
    box-shadow: 0 8px 18px rgba(101, 60, 245, 0.28);
    flex-shrink: 0;
}

.brand-name {
    margin: 0;
    color: var(--ink);
    font-size: 16px;
    font-weight: 750;
    letter-spacing: -0.02em;
    line-height: 1.2;
}

.brand-caption {
    margin: 2px 0 0;
    color: var(--muted);
    font-size: 12px;
}

#theme-toggle {
    width: auto !important;
    margin-left: auto !important;
    min-height: 40px !important;
    padding: 0 16px !important;
    border: 1px solid var(--line) !important;
    border-radius: 999px !important;
    background: #ffffff !important;
    color: #344054 !important;
    box-shadow: 0 2px 10px rgba(16, 24, 40, 0.05) !important;
    font-size: 13px !important;
    font-weight: 600 !important;
    transition: all 0.18s ease !important;
}

#theme-toggle:hover {
    border-color: #cfc4ff !important;
    background: var(--accent-soft) !important;
    color: var(--accent) !important;
}

/* === Hero Card === */
.hero {
    margin-bottom: 22px !important;
}

.hero-card {
    position: relative;
    overflow: hidden;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 28px;
    padding: 34px 38px;
    border: 1px solid #e7e4f7;
    border-radius: 22px;
    background: linear-gradient(118deg, #ffffff 0%, #faf8ff 54%, #eee8ff 100%);
    box-shadow: 0 12px 32px rgba(34, 28, 72, 0.055);
}

.hero-content {
    position: relative;
    z-index: 1;
    max-width: 580px;
}

.hero-visual {
    position: relative;
    z-index: 1;
    flex: 0 0 auto;
    display: flex;
    align-items: center;
    justify-content: center;
}

.eyebrow {
    display: inline-flex;
    align-items: center;
    gap: 7px;
    padding: 6px 12px;
    border: 1px solid var(--accent-border) !important;
    border-radius: 999px;
    background: var(--accent-soft) !important;
    color: var(--accent) !important;
    font-size: 11px;
    font-weight: 750;
    letter-spacing: 0.06em;
    text-transform: uppercase;
}

.hero h1 {
    margin: 16px 0 10px;
    color: #161e2e !important;
    font-size: clamp(28px, 3.4vw, 40px);
    font-weight: 800;
    letter-spacing: -0.04em;
    line-height: 1.12;
}

.hero h1 .hero-accent {
    color: var(--accent) !important;
}

.hero p {
    margin: 0;
    color: #5b6476 !important;
    font-size: 14.5px;
    line-height: 1.65;
}

.hero-meta {
    display: flex;
    flex-wrap: wrap;
    gap: 10px;
    margin-top: 20px;
}

.meta-chip {
    display: inline-flex;
    align-items: center;
    gap: 7px;
    padding: 7px 13px;
    border: 1px solid #e5e7f2 !important;
    border-radius: 10px;
    background: rgba(255, 255, 255, 0.94) !important;
    color: #344054 !important;
    font-size: 12px;
    font-weight: 600;
    box-shadow: 0 2px 6px rgba(16, 24, 40, 0.03);
}

.meta-chip svg {
    color: var(--accent) !important;
    flex-shrink: 0;
}

/* === Workspace Columns === */
.workspace-row {
    display: grid !important;
    grid-template-columns: repeat(2, minmax(0, 1fr)) !important;
    align-items: stretch !important;
    gap: 22px !important;
}

.upload-panel,
.results-panel {
    min-width: 0 !important;
    width: 100% !important;
    padding: 24px !important;
    border: 1px solid var(--line) !important;
    border-radius: 20px !important;
    background: var(--surface) !important;
    box-shadow: 0 8px 24px rgba(24, 30, 56, 0.045) !important;
}

.panel-heading {
    display: flex;
    align-items: flex-start;
    gap: 12px;
    margin-bottom: 18px;
}

.panel-icon {
    display: grid;
    place-items: center;
    width: 38px;
    height: 38px;
    border-radius: 11px;
    background: var(--accent-soft) !important;
    color: var(--accent) !important;
    flex-shrink: 0;
}

.panel-heading h2 {
    margin: 0 0 3px;
    color: var(--ink) !important;
    font-size: 17px;
    font-weight: 750;
    letter-spacing: -0.02em;
}

.panel-heading p {
    margin: 0;
    color: var(--muted) !important;
    font-size: 12.5px;
    line-height: 1.5;
}

/* === Upload Dropzone === */
.upload-panel .file-input {
    min-height: 255px !important;
    border: 1.5px dashed #cfc5f7 !important;
    border-radius: 16px !important;
    background: #faf9ff !important;
    transition: border-color 0.18s ease, background 0.18s ease !important;
    display: flex !important;
    align-items: center !important;
    justify-content: center !important;
    overflow: hidden !important;
}

.upload-panel .file-input:hover {
    border-color: var(--accent) !important;
    background: #f4f1ff !important;
}

.upload-panel .file-input > label,
.upload-panel .file-input [data-testid="block-label"] {
    display: none !important;
}

.upload-panel .file-input *,
.upload-panel .file-input .wrap,
.upload-panel .file-input .upload-container {
    background-color: transparent !important;
    color: #344054 !important;
}

.upload-panel .file-input button.upload-button,
.upload-panel .file-input [data-testid="upload-button"] {
    background: linear-gradient(135deg, #744dff 0%, #5b36f2 100%) !important;
    color: #ffffff !important;
    border: none !important;
    border-radius: 10px !important;
    padding: 10px 20px !important;
    font-weight: 650 !important;
    box-shadow: 0 6px 16px rgba(101, 60, 245, 0.28) !important;
}

.upload-panel .file-input svg {
    color: var(--accent) !important;
}

.upload-hint {
    margin: 13px 0 0;
    color: var(--muted) !important;
    font-size: 12px;
    line-height: 1.6;
}

/* === Prediction Banner Card === */
.result-banner {
    display: grid !important;
    grid-template-columns: 1.45fr 1fr !important;
    padding: 16px 18px !important;
    border-radius: 16px !important;
    background: linear-gradient(130deg, #271754 0%, #43228f 56%, #341a73 100%) !important;
    box-shadow: 0 10px 24px rgba(48, 25, 107, 0.22) !important;
    gap: 14px !important;
    margin-bottom: 16px !important;
    border: 1px solid rgba(255, 255, 255, 0.08) !important;
}

.result-banner > div,
.result-banner .gr-textbox,
.result-banner [data-testid="textbox"] {
    min-width: 0 !important;
    width: 100% !important;
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
    padding: 0 !important;
}

.result-banner label,
.result-banner [data-testid="block-label"],
.result-banner span[data-testid="block-info"] {
    background: transparent !important;
    border: none !important;
    color: #ffffff !important;
    font-size: 12.5px !important;
    font-weight: 650 !important;
    padding: 0 0 6px 0 !important;
    margin: 0 !important;
}

.result-banner .result-box input,
.result-banner .result-box textarea {
    background: #ffffff !important;
    color: #161e2e !important;
    border: 1px solid #ffffff !important;
    border-radius: 10px !important;
    padding: 10px 13px !important;
    font-size: 14px !important;
    font-weight: 600 !important;
    white-space: nowrap !important;
    overflow: hidden !important;
    text-overflow: ellipsis !important;
    box-shadow: 0 2px 8px rgba(0, 0, 0, 0.08) !important;
}

.result-banner .result-box input::placeholder,
.result-banner .result-box textarea::placeholder {
    color: #475467 !important;
    opacity: 1 !important;
}

.result-banner .confidence-box input,
.result-banner .confidence-box textarea {
    background: rgba(255, 255, 255, 0.13) !important;
    color: #ffffff !important;
    border: 1px solid rgba(255, 255, 255, 0.18) !important;
    border-radius: 10px !important;
    padding: 10px 13px !important;
    font-size: 15px !important;
    font-weight: 700 !important;
    white-space: nowrap !important;
}

.result-banner .confidence-box input::placeholder,
.result-banner .confidence-box textarea::placeholder {
    color: rgba(255, 255, 255, 0.72) !important;
    opacity: 1 !important;
}

/* === Preview Card === */
.results-panel .preview-image {
    overflow: hidden;
    border: 1px solid var(--line) !important;
    border-radius: 16px !important;
    background: #fcfcff !important;
}

.results-panel .preview-image .image-container,
.results-panel .preview-image .empty,
.results-panel .preview-image [data-testid="image"] {
    background: #fcfcff !important;
    color: #98a2b3 !important;
}

.results-panel .preview-image [data-testid="block-label"] {
    background: var(--accent-soft) !important;
    color: var(--accent) !important;
    border: 1px solid var(--accent-border) !important;
    border-radius: 8px !important;
    font-size: 12px !important;
    font-weight: 650 !important;
    margin: 10px 0 0 10px !important;
    padding: 4px 10px !important;
}

.results-panel .preview-image img {
    object-fit: contain;
}

/* === Disclaimer Note === */
.note-card {
    display: flex;
    align-items: center;
    gap: 11px;
    margin-top: 20px;
    padding: 13px 16px;
    border: 1px solid #e4e2f3;
    border-radius: 14px;
    background: #f8f7fd;
    color: #525d73;
    font-size: 12px;
    line-height: 1.55;
}

.note-icon {
    flex: 0 0 auto;
    display: grid;
    place-items: center;
    color: var(--accent);
}

.note-card strong {
    color: #1e293b;
}

/* === Footer Credit === */
.credit {
    display: flex;
    align-items: center;
    justify-content: center;
    gap: 6px;
    margin: 22px 0 0;
    padding: 18px 0 4px;
    border-top: 1px solid var(--line);
    color: #687386;
    font-size: 12px;
    text-align: center;
}

.credit strong {
    color: var(--accent);
    font-weight: 700;
}

/* === Dark Mode === */
html.dark-mode {
    color-scheme: dark;
    --page: #0f111a;
    --surface: #181b26;
    --surface-soft: #202433;
    --ink: #f3f4f9;
    --muted: #a6aec2;
    --line: #2d3244;
    --accent-soft: #29224a;
    --accent-border: #43377a;
}

html.dark-mode,
html.dark-mode body,
html.dark-mode .gradio-container {
    background:
        radial-gradient(circle at 12% 8%, rgba(124, 84, 255, 0.14), transparent 34%),
        radial-gradient(circle at 92% 94%, rgba(124, 84, 255, 0.14), transparent 36%),
        var(--page) !important;
    color: var(--ink) !important;
}

html.dark-mode .brand-name,
html.dark-mode .hero h1,
html.dark-mode .panel-heading h2,
html.dark-mode .note-card strong {
    color: var(--ink);
}

html.dark-mode .hero h1 .hero-accent,
html.dark-mode .credit strong {
    color: #a992ff;
}

html.dark-mode .brand-caption,
html.dark-mode .hero p,
html.dark-mode .panel-heading p,
html.dark-mode .upload-hint,
html.dark-mode .credit {
    color: var(--muted);
}

html.dark-mode .hero-card {
    border-color: #322f4b !important;
    background: linear-gradient(118deg, #181b26 0%, #1e1c33 56%, #262047 100%) !important;
    box-shadow: 0 12px 32px rgba(0, 0, 0, 0.28) !important;
}

html.dark-mode .eyebrow {
    border-color: var(--accent-border) !important;
    background: var(--accent-soft) !important;
    color: #c8baff !important;
}

html.dark-mode .meta-chip {
    border-color: #34394d !important;
    background: #212536 !important;
    color: #dce0ec !important;
}

html.dark-mode .meta-chip svg,
html.dark-mode .panel-icon,
html.dark-mode .note-icon {
    color: #b49eff !important;
}

html.dark-mode .panel-icon {
    background: var(--accent-soft) !important;
}

html.dark-mode .upload-panel,
html.dark-mode .results-panel {
    border-color: var(--line) !important;
    background: var(--surface) !important;
}

html.dark-mode #theme-toggle {
    border-color: var(--line) !important;
    background: var(--surface) !important;
    color: var(--ink) !important;
}

html.dark-mode .upload-panel .file-input {
    border-color: #524785 !important;
    background: #1d1c2b !important;
}

html.dark-mode .upload-panel .file-input:hover {
    border-color: #8b6eff !important;
    background: #252238 !important;
}

html.dark-mode .upload-panel .file-input *,
html.dark-mode .upload-panel .file-input .wrap,
html.dark-mode .upload-panel .file-input .upload-container {
    color: #dce0ec !important;
}

html.dark-mode .results-panel .preview-image {
    border-color: var(--line) !important;
    background: var(--surface-soft) !important;
}

html.dark-mode .results-panel .preview-image .image-container,
html.dark-mode .results-panel .preview-image .empty,
html.dark-mode .results-panel .preview-image [data-testid="image"] {
    background: var(--surface-soft) !important;
    color: #98a2b3 !important;
}

html.dark-mode .results-panel .preview-image [data-testid="block-label"] {
    background: var(--accent-soft) !important;
    color: #c8baff !important;
    border-color: var(--accent-border) !important;
}

html.dark-mode .note-card {
    border-color: #32344a !important;
    background: #1a1c29 !important;
    color: #bcc3d4 !important;
}

html.dark-mode .credit {
    border-color: var(--line) !important;
}

@media (max-width: 860px) {
    .hero-card {
        flex-direction: column;
        align-items: flex-start;
        padding: 26px 22px;
    }

    .hero-visual {
        display: none;
    }

    .workspace-row {
        grid-template-columns: 1fr !important;
    }
}

@media (max-width: 640px) {
    .gradio-container {
        padding: 14px 14px 24px !important;
    }

    .topbar {
        margin-bottom: 16px !important;
    }

    .upload-panel,
    .results-panel {
        padding: 18px !important;
        border-radius: 16px !important;
    }

    .result-banner {
        grid-template-columns: 1fr !important;
    }
}
"""

with gr.Blocks(title="Deepfake Detector") as demo:
    with gr.Row(elem_classes=["topbar"]):
        gr.HTML(
            """
            <div class="brand">
                <div class="brand-mark" aria-hidden="true">
                    <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
                        <polygon points="12 2 2 7 12 12 22 7 12 2"></polygon>
                        <polyline points="2 12 12 17 22 12"></polyline>
                        <polyline points="2 17 12 22 22 17"></polyline>
                    </svg>
                </div>
                <div>
                    <p class="brand-name">Deepfake Detector</p>
                    <p class="brand-caption">Media authenticity checker</p>
                </div>
            </div>
            """
        )
        theme_toggle = gr.Button(
            "☾  Dark Mode",
            variant="secondary",
            scale=0,
            min_width=138,
            elem_id="theme-toggle",
        )

    theme_toggle.click(
        fn=None,
        js="""() => {
            const root = document.documentElement;
            const isDark = root.classList.toggle("dark-mode");
            const button = document.querySelector("#theme-toggle");
            if (button) button.textContent = isDark ? "☀  Light Mode" : "☾  Dark Mode";
            return [];
        }""",
        api_visibility="private",
    )

    gr.HTML(
        """
        <section class="hero-card">
            <div class="hero-content">
                <div class="eyebrow">
                    <svg width="13" height="13" viewBox="0 0 24 24" fill="currentColor" aria-hidden="true">
                        <path d="M12 2l2.1 5.9L20 10l-5.9 2.1L12 18l-2.1-5.9L4 10l5.9-2.1L12 2zm7 12l1.1 2.9L23 18l-2.9 1.1L19 22l-1.1-2.9L15 18l2.9-1.1L19 14z"/>
                    </svg>
                    AI MEDIA CHECK
                </div>
                <h1>Check a photo or video in <span class="hero-accent">seconds.</span></h1>
                <p>
                    Upload your media to get an AI-generated authenticity estimate.
                    Review the result and see if your media is real or potentially AI-generated.
                </p>
                <div class="hero-meta">
                    <span class="meta-chip">
                        <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="3" y="3" width="18" height="18" rx="3"/><circle cx="8.5" cy="8.5" r="1.5"/><path d="M21 15l-5-5L5 21"/></svg>
                        JPG, PNG
                    </span>
                    <span class="meta-chip">
                        <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="2" y="6" width="14" height="12" rx="2"/><path d="M22 8l-6 4 6 4V8z"/></svg>
                        MP4, MOV
                    </span>
                    <span class="meta-chip">
                        <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polygon points="13 2 3 14 12 14 11 22 21 10 12 10 13 2"/></svg>
                        Fast, simple analysis
                    </span>
                </div>
            </div>
            <div class="hero-visual" aria-hidden="true">
                <svg width="248" height="176" viewBox="0 0 248 176" fill="none" xmlns="http://www.w3.org/2000/svg">
                    <defs>
                        <linearGradient id="cardGrad1" x1="0" y1="0" x2="1" y2="1">
                            <stop offset="0%" stop-color="#b9a4ff"/>
                            <stop offset="100%" stop-color="#7c54ff"/>
                        </linearGradient>
                        <linearGradient id="cardGrad2" x1="0" y1="0" x2="1" y2="1">
                            <stop offset="0%" stop-color="#c9b8ff"/>
                            <stop offset="100%" stop-color="#8b66ff"/>
                        </linearGradient>
                        <linearGradient id="shieldGrad" x1="0" y1="0" x2="1" y2="1">
                            <stop offset="0%" stop-color="#865dff"/>
                            <stop offset="100%" stop-color="#5b34eb"/>
                        </linearGradient>
                        <filter id="softShadow" x="-15%" y="-15%" width="130%" height="140%">
                            <feDropShadow dx="0" dy="10" stdDeviation="10" flood-color="#5b34eb" flood-opacity="0.18"/>
                        </filter>
                    </defs>
                    <ellipse cx="126" cy="92" rx="102" ry="44" transform="rotate(-14 126 92)" stroke="#cfc2ff" stroke-width="1.5" stroke-dasharray="4 4"/>
                    <g transform="translate(26 24) rotate(-8)" filter="url(#softShadow)">
                        <rect width="106" height="78" rx="14" fill="url(#cardGrad1)" stroke="#ffffff" stroke-opacity="0.7" stroke-width="2"/>
                        <circle cx="32" cy="27" r="7" fill="#ffffff" fill-opacity="0.85"/>
                        <path d="M16 62L42 36L62 55L76 42L92 62H16Z" fill="#ffffff" fill-opacity="0.78"/>
                    </g>
                    <g transform="translate(114 42) rotate(7)" filter="url(#softShadow)">
                        <rect width="108" height="78" rx="14" fill="url(#cardGrad2)" stroke="#ffffff" stroke-opacity="0.7" stroke-width="2"/>
                        <polygon points="46,25 46,53 69,39" fill="#ffffff" fill-opacity="0.9"/>
                    </g>
                    <g transform="translate(94 84)" filter="url(#softShadow)">
                        <path d="M30 2L56 12V32C56 49 44 63 30 69C16 63 4 49 4 32V12L30 2Z" fill="url(#shieldGrad)" stroke="#ffffff" stroke-width="3"/>
                        <path d="M20 35L27 42L41 27" stroke="#ffffff" stroke-width="4" stroke-linecap="round" stroke-linejoin="round"/>
                    </g>
                </svg>
            </div>
        </section>
        """,
        elem_classes=["hero"],
    )

    with gr.Row(elem_classes=["workspace-row"]):
        with gr.Column(scale=1, elem_classes=["panel", "upload-panel"]):
            gr.HTML(
                """
                <div class="panel-heading">
                    <div class="panel-icon" aria-hidden="true">
                        <svg width="19" height="19" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
                            <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/>
                            <polyline points="17 8 12 3 7 8"/>
                            <line x1="12" y1="3" x2="12" y2="15"/>
                        </svg>
                    </div>
                    <div>
                        <h2>Upload your media</h2>
                        <p>Select a photo or video file from your device.</p>
                    </div>
                </div>
                """
            )
            file_input = gr.File(
                label="Drop your file here",
                file_types=[".jpg", ".jpeg", ".png", ".mp4", ".mov"],
                elem_classes=["file-input"],
            )
            gr.HTML(
                """
                <p class="upload-hint">
                    Accepted formats: JPG, PNG, JPEG, MP4 and MOV.<br>
                    Video analysis currently checks the first frame.
                </p>
                """
            )

        with gr.Column(scale=1, elem_classes=["panel", "results-panel"]):
            gr.HTML(
                """
                <div class="panel-heading">
                    <div class="panel-icon" aria-hidden="true">
                        <svg width="19" height="19" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
                            <line x1="18" y1="20" x2="18" y2="10"/>
                            <line x1="12" y1="20" x2="12" y2="4"/>
                            <line x1="6" y1="20" x2="6" y2="14"/>
                        </svg>
                    </div>
                    <div>
                        <h2>Analysis result</h2>
                        <p>Your prediction and media preview will show up here.</p>
                    </div>
                </div>
                """
            )
            with gr.Row(elem_classes=["result-banner"]):
                prediction = gr.Textbox(
                    label="Prediction",
                    placeholder="Upload a file to begin",
                    interactive=False,
                    lines=1,
                    max_lines=1,
                    elem_classes=["result-box"],
                )
                confidence = gr.Textbox(
                    label="Confidence",
                    placeholder="—",
                    interactive=False,
                    lines=1,
                    max_lines=1,
                    elem_classes=["confidence-box"],
                )
            preview = gr.Image(
                label="Media preview",
                interactive=False,
                height=260,
                elem_classes=["preview-image"],
            )

    gr.HTML(
        """
        <div class="note-card">
            <span class="note-icon" aria-hidden="true">
                <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
                    <circle cx="12" cy="12" r="10"/>
                    <line x1="12" y1="16" x2="12" y2="12"/>
                    <line x1="12" y1="8" x2="12.01" y2="8"/>
                </svg>
            </span>
            <span>
                <strong>AI results are estimates, not proof.</strong>
                Use them as a reference and consider other evidence and context before
                drawing conclusions about any media.
            </span>
        </div>
        <p class="credit">
            <span>&lt;/&gt;</span> Designed &amp; developed by <strong>Shevin Rukshan Rathnasinghe</strong>
        </p>
        """
    )

    def handle_input(file_obj):
        return predict_file(file_obj)

    file_input.change(
        fn=handle_input,
        inputs=file_input,
        outputs=[prediction, confidence, preview],
    )

    demo.load(
        fn=None,
        js="""() => {
            document.body.classList.remove("dark");
            document.documentElement.classList.remove("dark");
        }""",
    )

demo.launch(
    theme=gr.themes.Soft(
        primary_hue="violet",
        secondary_hue="emerald",
        neutral_hue="slate",
    ),
    css=APP_CSS,
    footer_links=[],
)
