from __future__ import annotations

import json
from html import escape
from pathlib import Path

import pandas as pd
import streamlit as st
import torch
from PIL import Image
from torchvision import transforms
from ultralytics import YOLO

from train_model import build_model


ARTIFACT_DIR = Path("model_artifacts")
MODEL_PATH = ARTIFACT_DIR / "fish_doorbell_model.pt"
METADATA_PATH = ARTIFACT_DIR / "metadata.json"


st.set_page_config(page_title="Fish Doorbell", layout="wide")

st.markdown(
    """
    <style>
    :root {
        --ink: #07111f;
        --deep: #0c2538;
        --water: #0e8da8;
        --aqua: #7ee3d2;
        --coral: #f05d4f;
        --gold: #f4c542;
        --mist: #eef8f8;
        --line: #cddfe2;
        --slate: #536b7c;
        --green: #36c47f;
    }
    .stApp {
        background:
            radial-gradient(circle at 13% 8%, rgba(126, 227, 210, 0.28), transparent 28%),
            linear-gradient(180deg, #f7fcfb 0%, #ffffff 46%, #f3f8fb 100%);
        color: var(--ink);
    }
    .main .block-container {
        padding-top: 1.25rem;
        max-width: 1180px;
    }
    h1, h2, h3, p, label, span, div {
        letter-spacing: 0 !important;
    }
    h1 {
        color: var(--ink);
        font-size: clamp(2.5rem, 5vw, 4.7rem);
        line-height: .98;
        font-weight: 900;
    }
    h2, h3 {
        color: var(--ink);
    }
    p, label, .stMarkdown, .stCaptionContainer {
        color: var(--slate);
    }
    .doorbell-shell {
        border: 1px solid var(--line);
        background: rgba(255, 255, 255, 0.82);
        border-radius: 8px;
        padding: 1.35rem 1.45rem 1.55rem 1.45rem;
        box-shadow: 0 18px 42px rgba(7, 17, 31, 0.08);
    }
    .status-pill {
        display: inline-flex;
        align-items: center;
        gap: .45rem;
        border: 0;
        background: transparent;
        color: var(--water);
        border-radius: 0;
        padding: 0;
        font-size: .92rem;
        font-weight: 900;
        letter-spacing: .16em !important;
        text-transform: uppercase;
    }
    .alert-pill {
        background: var(--coral);
        color: #ffffff;
        border-radius: 999px;
        padding: .36rem .72rem;
        letter-spacing: .04em !important;
    }
    .metric-box {
        border: 1px solid var(--line);
        border-top: 5px solid var(--gold);
        background: rgba(255, 255, 255, 0.9);
        padding: 1.1rem 1.2rem;
        border-radius: 8px;
        min-height: 112px;
        box-shadow: 0 12px 24px rgba(7,17,31,0.06);
    }
    .metric-box strong {
        color: var(--ink);
        font-size: 1.8rem;
        line-height: 1.1;
    }
    .metric-box p {
        color: var(--slate) !important;
    }
    .prediction {
        border: 1px solid var(--line);
        border-left: 7px solid var(--water);
        background: rgba(255, 255, 255, 0.92);
        padding: 1.15rem 1.2rem;
        border-radius: 8px;
        box-shadow: 0 16px 30px rgba(7,17,31,0.08);
    }
    .prediction h2 {
        color: var(--ink);
        margin-bottom: .2rem;
        font-weight: 900;
    }
    .stButton>button, .stDownloadButton>button {
        background: var(--water);
        color: #ffffff;
        border: 0;
        border-radius: 8px;
        font-weight: 800;
        box-shadow: 0 8px 16px rgba(14,141,168,0.22);
    }
    .stButton>button:hover, .stDownloadButton>button:hover {
        background: var(--gold);
        color: var(--ink);
    }
    .stFileUploader {
        border: 1px dashed #b7d2d6;
        border-radius: 8px;
        padding: .75rem;
        background: rgba(255,255,255,0.72);
    }
    .stAlert {
        background: rgba(255,255,255,0.72);
        color: var(--slate);
        border: 1px solid var(--line);
    }
    [data-testid="stImage"] {
        border: 1px solid var(--line);
        border-radius: 8px;
        overflow: hidden;
        box-shadow: 0 16px 30px rgba(7,17,31,0.08);
    }
    .gate-scene {
        position: relative;
        height: 360px;
        border: 1px solid var(--line);
        border-radius: 8px;
        overflow: hidden;
        background:
            linear-gradient(180deg, rgba(126,227,210,.9) 0%, rgba(14,141,168,.72) 42%, rgba(12,37,56,.96) 100%);
        box-shadow: 0 22px 42px rgba(7,17,31,0.14);
        perspective: 980px;
        isolation: isolate;
    }
    .gate-scene::before {
        content: "";
        position: absolute;
        inset: 0;
        background:
            linear-gradient(120deg, transparent 0 22%, rgba(255,255,255,.2) 23%, transparent 28% 100%),
            repeating-linear-gradient(180deg, rgba(255,255,255,.13) 0 2px, transparent 2px 28px);
        opacity: .45;
        animation: waterDrift 5.4s linear infinite;
        z-index: 0;
    }
    .gate-frame {
        position: absolute;
        left: 50%;
        bottom: 28px;
        width: min(74%, 360px);
        height: 276px;
        transform: translateX(-50%);
        border: 12px solid #173445;
        border-bottom-width: 16px;
        border-radius: 8px 8px 4px 4px;
        background: linear-gradient(180deg, rgba(9,42,57,.82), rgba(4,17,28,.94));
        box-shadow: inset 0 0 34px rgba(126,227,210,.22), 0 18px 32px rgba(0,0,0,.22);
        z-index: 2;
    }
    .gate-light {
        position: absolute;
        inset: 18px;
        border-radius: 4px;
        background:
            radial-gradient(circle at 50% 54%, rgba(244,197,66,.9), rgba(244,197,66,.22) 32%, transparent 60%),
            linear-gradient(180deg, rgba(126,227,210,.28), rgba(12,37,56,.06));
        opacity: .24;
        transition: opacity .45s ease;
    }
    .gate-scene.open .gate-light {
        opacity: .92;
    }
    .gate-door {
        position: absolute;
        top: 0;
        width: 50.5%;
        height: 100%;
        background:
            linear-gradient(90deg, rgba(255,255,255,.12), transparent 28%),
            repeating-linear-gradient(90deg, #315263 0 3px, #244352 3px 52px);
        border: 1px solid rgba(255,255,255,.16);
        box-shadow: inset 0 0 24px rgba(0,0,0,.24);
        transition: transform 1s cubic-bezier(.2,.84,.26,1);
        z-index: 3;
    }
    .gate-door.left {
        left: 0;
        transform-origin: left center;
    }
    .gate-door.right {
        right: 0;
        transform-origin: right center;
    }
    .gate-scene.open .gate-door.left {
        transform: rotateY(-72deg);
    }
    .gate-scene.open .gate-door.right {
        transform: rotateY(72deg);
    }
    .gate-handle {
        position: absolute;
        top: 50%;
        width: 13px;
        height: 38px;
        margin-top: -19px;
        border-radius: 999px;
        background: var(--gold);
        box-shadow: 0 0 16px rgba(244,197,66,.55);
    }
    .gate-door.left .gate-handle {
        right: 18px;
    }
    .gate-door.right .gate-handle {
        left: 18px;
    }
    .visitor-card {
        position: absolute;
        left: 50%;
        top: 47%;
        width: calc(100% - 56px);
        max-width: 290px;
        transform: translate(-50%, -50%) scale(.94);
        text-align: center;
        color: #ffffff;
        opacity: 0;
        transition: opacity .35s ease .5s, transform .55s ease .5s;
        z-index: 2;
    }
    .gate-scene.open .visitor-card {
        opacity: 1;
        transform: translate(-50%, -50%) scale(1);
    }
    .visitor-card strong {
        display: block;
        color: #ffffff;
        font-size: clamp(1.7rem, 4vw, 2.45rem);
        font-weight: 900;
        line-height: 1.02;
    }
    .visitor-card span {
        display: inline-flex;
        margin-top: .65rem;
        padding: .36rem .72rem;
        border-radius: 999px;
        background: rgba(255,255,255,.18);
        color: #ffffff;
        font-weight: 800;
    }
    .bubbles {
        position: absolute;
        inset: 0;
        pointer-events: none;
        z-index: 1;
    }
    .bubble {
        position: absolute;
        bottom: -30px;
        width: var(--size);
        height: var(--size);
        left: var(--left);
        border: 1px solid rgba(255,255,255,.58);
        border-radius: 50%;
        background: rgba(255,255,255,.12);
        animation: rise var(--duration) ease-in infinite;
        animation-delay: var(--delay);
    }
    .gate-caption {
        position: absolute;
        left: 18px;
        right: 18px;
        top: 16px;
        display: flex;
        justify-content: space-between;
        gap: 12px;
        z-index: 4;
        color: #ffffff;
        font-weight: 900;
        text-transform: uppercase;
        font-size: .78rem;
    }
    .gate-caption span {
        color: #ffffff;
        background: rgba(7,17,31,.28);
        border: 1px solid rgba(255,255,255,.18);
        border-radius: 999px;
        padding: .32rem .62rem;
        white-space: nowrap;
    }
    @keyframes rise {
        0% { transform: translateY(0) scale(.78); opacity: 0; }
        14% { opacity: .85; }
        100% { transform: translateY(-380px) scale(1.25); opacity: 0; }
    }
    @keyframes waterDrift {
        from { transform: translateY(0); }
        to { transform: translateY(-28px); }
    }
    @media (max-width: 760px) {
        .gate-scene {
            height: 318px;
        }
        .gate-frame {
            width: 84%;
            height: 236px;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def render_gate(opened: bool, species: str = "Waiting", confidence: float | None = None) -> None:
    state = "open" if opened else "closed"
    confidence_text = "Awaiting upload" if confidence is None else f"{confidence:.1%} confidence"
    visitor = escape(species if opened else "Pond Gate")
    st.markdown(
        f"""
        <div class="gate-scene {state}">
            <div class="gate-caption">
                <span>{"Access Open" if opened else "Door Locked"}</span>
                <span>{escape(confidence_text)}</span>
            </div>
            <div class="bubbles">
                <i class="bubble" style="--left:8%;--size:13px;--duration:5.2s;--delay:.1s;"></i>
                <i class="bubble" style="--left:21%;--size:8px;--duration:4.4s;--delay:1.2s;"></i>
                <i class="bubble" style="--left:64%;--size:16px;--duration:6.1s;--delay:.5s;"></i>
                <i class="bubble" style="--left:82%;--size:10px;--duration:4.9s;--delay:1.8s;"></i>
            </div>
            <div class="gate-frame">
                <div class="gate-light"></div>
                <div class="visitor-card">
                    <strong>{visitor}</strong>
                    <span>{"Identified fish" if opened else "Ready to scan"}</span>
                </div>
                <div class="gate-door left"><span class="gate-handle"></span></div>
                <div class="gate-door right"><span class="gate-handle"></span></div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource
def load_artifacts(model_mtime: float | None, metadata_mtime: float | None):
    if not MODEL_PATH.exists():
        return None, None

    metadata = {}
    if METADATA_PATH.exists():
        metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))

    try:
        model = YOLO(str(MODEL_PATH))
        model_metadata = {
            **metadata,
            "runtime": "ultralytics",
            "labels": {int(k): v for k, v in model.names.items()},
            "image_size": int(metadata.get("image_size", 640)),
        }
        return model, model_metadata
    except Exception as yolo_error:
        if not metadata or "labels" not in metadata:
            return None, {"load_error": str(yolo_error)}

    labels = {int(k): v for k, v in metadata["labels"].items()}
    model = build_model(len(labels), pretrained=False)
    model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu"))
    model.eval()
    metadata["runtime"] = "torch_classifier"
    metadata["labels"] = labels
    return model, metadata


def preprocess(image: Image.Image, image_size: int):
    transform = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )
    return transform(image.convert("RGB")).unsqueeze(0)


def predict(image: Image.Image, model, metadata):
    if metadata.get("runtime") == "ultralytics":
        results = model.predict(image, imgsz=metadata.get("image_size", 640), verbose=False)
        result = results[0]
        labels = {int(k): v for k, v in result.names.items()}

        if result.probs is not None:
            rows = [
                {"Fish": labels[int(idx)], "Confidence": float(result.probs.data[int(idx)])}
                for idx in result.probs.top5
            ]
            return rows, None

        if result.boxes is None or len(result.boxes) == 0:
            return [{"Fish": "No fish detected", "Confidence": 0.0}], None

        rows = [
            {
                "Fish": labels[int(cls)],
                "Confidence": float(conf),
            }
            for cls, conf in zip(result.boxes.cls.tolist(), result.boxes.conf.tolist())
        ]
        rows.sort(key=lambda row: row["Confidence"], reverse=True)
        annotated = Image.fromarray(result.plot()[..., ::-1])
        return rows, annotated

    tensor = preprocess(image, metadata["image_size"])
    with torch.no_grad():
        probabilities = torch.softmax(model(tensor), dim=1).squeeze(0)
    labels = metadata["labels"]
    rows = [
        {"Fish": labels[idx], "Confidence": float(prob)}
        for idx, prob in enumerate(probabilities.tolist())
    ]
    rows.sort(key=lambda row: row["Confidence"], reverse=True)
    return rows, None


model_mtime = MODEL_PATH.stat().st_mtime if MODEL_PATH.exists() else None
metadata_mtime = METADATA_PATH.stat().st_mtime if METADATA_PATH.exists() else None
model, metadata = load_artifacts(model_mtime, metadata_mtime)

st.markdown(
    """
    <div class="doorbell-shell">
        <span class="status-pill">Fish Door Bell</span>
        <h1 style="margin: .55rem 0 .35rem 0;">Fish Doorbell</h1>
        <p style="margin: 0; max-width: 760px; font-size: 1.1rem; line-height: 1.65;">
            Upload a fish image and the classifier identifies the species, then opens the pond door for the recognized visitor.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

left, right = st.columns([0.58, 0.42], gap="large")

with left:
    st.markdown("### Visitor Camera")
    uploaded = st.file_uploader("Upload fish image", type=["jpg", "jpeg", "png", "webp"])
    if uploaded:
        image = Image.open(uploaded).convert("RGB")
        st.image(image, caption="Incoming fish frame", use_container_width=True)
    else:
        st.info("Upload an image to ring the fish doorbell.")

with right:
    st.markdown("### Pond Door")
    if model is None or metadata is None:
        render_gate(False)
        st.markdown(
            '<span class="status-pill alert-pill">MODEL NOT TRAINED</span>',
            unsafe_allow_html=True,
        )
        st.caption("Add a valid model file to model_artifacts, then refresh this page.")
    elif metadata.get("load_error"):
        render_gate(False)
        st.markdown(
            '<span class="status-pill alert-pill">MODEL LOAD ERROR</span>',
            unsafe_allow_html=True,
        )
        st.error(metadata["load_error"])
    elif uploaded:
        rows, annotated = predict(image, model, metadata)
        top = rows[0]
        door_opens = top["Confidence"] > 0 and top["Fish"] != "No fish detected"
        render_gate(door_opens, top["Fish"], top["Confidence"])
        st.markdown(
            f"""
            <div class="prediction">
                <span class="status-pill">BELL RANG</span>
                <h2>{escape(top["Fish"])}</h2>
                <p style="margin:0;">Confidence: {top["Confidence"]:.1%}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if annotated is not None:
            st.image(annotated, caption="Detected fish", use_container_width=True)
        chart_df = pd.DataFrame(rows)
        chart_df = chart_df.groupby("Fish", as_index=False)["Confidence"].max()
        st.bar_chart(chart_df.set_index("Fish"))
    else:
        render_gate(False)
        st.markdown(
            """
            <div class="metric-box">
                <strong>Ready</strong>
                <p style="margin:.3rem 0 0 0;">Waiting for an underwater visitor.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
