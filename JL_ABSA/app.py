import html
import json
import sys
import time
from pathlib import Path
from typing import Optional

import pandas as pd
import streamlit as st
import torch

from backend import ABSAService

# Make parent workspace importable (joint_absa.py lives one level up).
ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from inference import load_model  # noqa: E402


DEFAULT_MODEL_DIR = ROOT_DIR / "models" / "cross_model" / "best"


def get_service(model_dir: str, device: Optional[str]) -> ABSAService:
    """Load ABSA service with session-state caching based on model_dir + device combination."""
    if "absa_service_cache" not in st.session_state:
        st.session_state.absa_service_cache = {}
    
    cache = st.session_state.absa_service_cache
    cache_key = (str(model_dir), device)
    
    if cache_key not in cache:
        print(f"[DEBUG] Cache MISS: Loading {model_dir} on device={device}")
        trainer = load_model(model_dir=model_dir, device=device)
        service = ABSAService(trainer)
        print(f"[DEBUG] ✓ Loaded model on device: {service.device}")
        cache[cache_key] = service
    else:
        print(f"[DEBUG] Cache HIT: Using cached service from {cache_key}")
    
    return cache[cache_key]


def to_dataframe(predictions):
    if not predictions:
        return pd.DataFrame(columns=["aspect", "from", "to", "sentiment", "confidence"])
    df = pd.DataFrame(predictions)
    if "confidence" in df.columns:
        df["confidence"] = df["confidence"].astype(float).round(4)
    return df


def render_token_heatmap(token_items):
    chips = []
    for item in token_items:
        token = str(item["token"])
        score = float(item["score"])

        # Replace common SentencePiece boundary marker for readability.
        token = token.replace("▁", " ")
        token = html.escape(token)

        intensity = min(1.0, abs(score))
        if score >= 0:
            bg = f"rgba(30, 136, 229, {0.12 + 0.55 * intensity})"
        else:
            bg = f"rgba(229, 57, 53, {0.12 + 0.55 * intensity})"

        chips.append(
            f"<span style='display:inline-block;margin:2px;padding:2px 6px;border-radius:8px;background:{bg};font-size:12px;'>{token} ({score:.2f})</span>"
        )
    return "".join(chips)


def set_custom_style():
    st.markdown(
        """
        <style>
        .stApp {
            background: radial-gradient(circle at 10% 20%, #1b2333 0%, #121826 45%, #0a0f1a 100%);
            color: #e6edf3;
            font-family: 'IBM Plex Sans', 'Segoe UI', sans-serif;
        }
        .block-card {
            background: rgba(20, 28, 42, 0.85);
            border: 1px solid rgba(94, 166, 255, 0.28);
            border-radius: 14px;
            padding: 0.75rem 1rem;
            margin-bottom: 0.6rem;
            color: #dce6f3;
        }
        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, #0f1524 0%, #101a2b 100%);
            border-right: 1px solid rgba(94, 166, 255, 0.16);
        }
        .stCaption, .stMarkdown, .stText {
            color: #c7d5e5;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def main():
    st.set_page_config(
        page_title="Joint ABSA Web App",
        page_icon="AI",
        layout="wide",
    )
    set_custom_style()

    st.title("Joint ABSA Studio")
    st.caption("High-precision Aspect Term Extraction + Sentiment Classification with explainability")

    if "active_model_dir" not in st.session_state:
        st.session_state["active_model_dir"] = str(DEFAULT_MODEL_DIR)
    if "active_device_request" not in st.session_state:
        st.session_state["active_device_request"] = "auto"
    if "last_infer_latency_ms" not in st.session_state:
        st.session_state["last_infer_latency_ms"] = None
    if "last_batch_latency_ms" not in st.session_state:
        st.session_state["last_batch_latency_ms"] = None

    with st.sidebar:
        st.header("Model Control")
        device_options = ["auto", "cuda", "cpu"] if torch.cuda.is_available() else ["cpu"]

        with st.form("model_control_form", clear_on_submit=False):
            model_dir_input = st.text_input("Model directory", value=st.session_state["active_model_dir"])
            default_device_idx = device_options.index(st.session_state["active_device_request"]) if st.session_state["active_device_request"] in device_options else 0
            device_input = st.selectbox("Device", device_options, index=default_device_idx)
            apply_clicked = st.form_submit_button("Apply Model Config", use_container_width=True)

        st.caption(f"Torch: {torch.__version__}")
        st.caption(f"CUDA available: {torch.cuda.is_available()}")

        if apply_clicked:
            config_changed = (
                st.session_state["active_model_dir"] != model_dir_input
                or st.session_state["active_device_request"] != device_input
            )
            st.session_state["active_model_dir"] = model_dir_input
            st.session_state["active_device_request"] = device_input
            if config_changed and "absa_service_cache" in st.session_state:
                st.session_state.absa_service_cache.clear()
            st.success("Applied model configuration")

        if st.button("Clear Cache & Reload", use_container_width=True):
            if "absa_service_cache" in st.session_state:
                st.session_state.absa_service_cache.clear()
            st.success("Cache cleared")

    model_dir = st.session_state["active_model_dir"]
    requested_device = st.session_state["active_device_request"]
    device = requested_device
    if requested_device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    if device == "cuda" and not torch.cuda.is_available():
        st.warning("CUDA was selected but is not available in current environment. Falling back to CPU.")
        device = "cpu"

    if requested_device == "auto":
        st.info(f"Resolved device: {device}")

    try:
        print(f"[DEBUG] Loading model with resolved device={device}")
        
        # Check if model already in cache
        cache_key = (str(model_dir), device)
        is_cached = ("absa_service_cache" in st.session_state and 
                    cache_key in st.session_state.absa_service_cache)
        
        if not is_cached:
            status_placeholder = st.empty()
            status_placeholder.info("⏳ Loading model... (first time, this may take ~30s)")
            service = get_service(model_dir, device)
            status_placeholder.success("✓ Model loaded successfully")
        else:
            service = get_service(model_dir, device)
        
        # Verify device with detailed info
        trainer_device_str = str(service.device)
        model_param_device = None
        
        # Get actual device from model parameters
        try:
            model_param_device = next(service.model.parameters()).device
            model_device_str = str(model_param_device)
        except StopIteration:
            model_device_str = "unknown"
        
        st.info(f"🔧 Service device: **{trainer_device_str}** | Model device: **{model_device_str}**")
        if model_param_device is not None and torch.cuda.is_available() and str(model_param_device).startswith("cuda"):
            try:
                cuda_idx = model_param_device.index if model_param_device.index is not None else 0
                gpu_name = torch.cuda.get_device_name(cuda_idx)
                allocated_mb = torch.cuda.memory_allocated(cuda_idx) / (1024 ** 2)
                st.caption(f"GPU: {gpu_name} | Allocated VRAM: {allocated_mb:.1f} MB")
            except Exception:
                pass
        
        # Additional verification
        if hasattr(service.model, 'encoder'):
            try:
                encoder_device = next(service.model.encoder.parameters()).device
                st.caption(f"📍 Encoder parameters on: {encoder_device}")
            except StopIteration:
                pass
        
    except Exception as exc:
        st.error("❌ Failed to load model. Check model directory and dependencies.")
        st.exception(exc)
        st.stop()

    tabs = st.tabs(["Inference", "Integrated Gradients", "Batch"])

    with tabs[0]:
        text = st.text_area(
            "Input sentence",
            value=st.session_state.get("last_text", "Great battery life but the keyboard is terrible."),
            height=130,
            help="Supports multi-aspect sentences.",
        )

        if st.button("Run Inference", type="primary", use_container_width=True):
            with st.spinner("Running inference..."):
                if device == "cuda":
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                predictions = service.predict(text)
                if device == "cuda":
                    torch.cuda.synchronize()
                st.session_state["last_infer_latency_ms"] = (time.perf_counter() - t0) * 1000.0

            st.session_state["last_text"] = text
            st.session_state["last_predictions"] = predictions

        predictions = st.session_state.get("last_predictions", [])
        infer_latency_ms = st.session_state.get("last_infer_latency_ms")

        if not predictions:
            st.info("Run inference to see extracted aspects.")
        else:
            c1, c2, c3 = st.columns(3)
            c1.metric("Aspects", len(predictions))
            c2.metric("Avg confidence", f"{sum(p['confidence'] for p in predictions)/len(predictions):.3f}")
            if infer_latency_ms is None:
                c3.metric("Positive ratio", f"{sum(1 for p in predictions if p['sentiment']=='positive')/len(predictions):.2f}")
            else:
                c3.metric("Latency", f"{infer_latency_ms:.1f} ms")

            st.dataframe(to_dataframe(predictions), use_container_width=True)
            st.code(json.dumps(predictions, ensure_ascii=False, indent=2), language="json")

    with tabs[1]:
        explain_text = st.text_area(
            "Text for explainability",
            value=st.session_state.get("last_text", "Great battery life but the keyboard is terrible."),
            height=110,
            key="explain_text_area",
        )

        if st.button("Prepare Aspects", use_container_width=True):
            with st.spinner("Extracting aspects..."):
                explain_preds = service.predict(explain_text)
            st.session_state["explain_text"] = explain_text
            st.session_state["explain_preds"] = explain_preds

        explain_preds = st.session_state.get("explain_preds", [])
        explain_text_state = st.session_state.get("explain_text", explain_text)

        if not explain_preds:
            st.warning("No prepared aspects. Click Prepare Aspects first.")
        else:
            options = [
                f"#{i} | {p['aspect']} | {p['sentiment']} | conf={p['confidence']:.3f}"
                for i, p in enumerate(explain_preds)
            ]
            chosen = st.selectbox("Select predicted aspect", options=options, index=0)
            chosen_idx = int(chosen.split("|")[0].strip().replace("#", ""))
            steps = st.slider("IG steps", min_value=8, max_value=64, step=4, value=32)
            aspect_focused = st.checkbox(
                "Aspect-focused IG (reduce CLS/global bias)",
                value=True,
                help="When enabled, IG attribution focuses more on aspect-related token pathway.",
            )

            if st.button("Run Integrated Gradients", type="primary", use_container_width=True):
                with st.spinner("Computing integrated gradients..."):
                    ig = service.explain_aspect_with_ig(
                        text=explain_text_state,
                        aspect_index=chosen_idx,
                        steps=steps,
                        aspect_focused=aspect_focused,
                        predictions=explain_preds,
                    )

                st.markdown("<div class='block-card'>Explainability result</div>", unsafe_allow_html=True)
                st.write(f"Target sentiment probability: {ig['target_sentiment_prob']:.4f}")

                token_df = pd.DataFrame(ig["tokens"])
                st.dataframe(token_df[["index", "token", "score", "offset_start", "offset_end"]], use_container_width=True)

                ranked = token_df.copy()
                ranked["abs_score"] = ranked["score"].abs()
                ranked = ranked.sort_values("abs_score", ascending=False).head(15)
                st.bar_chart(ranked.set_index("token")["score"])

                st.markdown(render_token_heatmap(ig["tokens"]), unsafe_allow_html=True)

    with tabs[2]:
        st.write("Upload a CSV with column name `Sentence` for batch inference.")
        upload = st.file_uploader("Upload CSV", type=["csv"], key="batch_upload")

        if upload is not None:
            df = pd.read_csv(upload)
            if "Sentence" not in df.columns:
                st.error("CSV must contain a column named Sentence")
            else:
                st.write(f"Rows: {len(df)}")
                max_rows = st.number_input("Max rows to process", min_value=1, max_value=max(1, len(df)), value=min(500, len(df)), step=1)
                run_batch = st.button("Run Batch Inference", use_container_width=True)

                if run_batch:
                    run_df = df.head(int(max_rows)).copy()
                    sentences = run_df["Sentence"].astype(str).tolist()

                    with st.spinner("Running batch inference with sentence cache..."):
                        if device == "cuda":
                            torch.cuda.synchronize()
                        t0 = time.perf_counter()
                        preds_list = service.predict_batch(sentences)
                        if device == "cuda":
                            torch.cuda.synchronize()
                        st.session_state["last_batch_latency_ms"] = (time.perf_counter() - t0) * 1000.0

                    out_rows = []
                    for sent, preds in zip(sentences, preds_list):
                        out_rows.append(
                            {
                                "Sentence": sent,
                                "num_aspects": len(preds),
                                "predictions": json.dumps(preds, ensure_ascii=False),
                            }
                        )

                    out_df = pd.DataFrame(out_rows)
                    st.dataframe(out_df, use_container_width=True)
                    batch_latency = st.session_state.get("last_batch_latency_ms")
                    if batch_latency is not None:
                        st.caption(f"Batch latency: {batch_latency:.1f} ms | Throughput: {len(sentences) / max(batch_latency / 1000.0, 1e-6):.2f} sentences/s")
                    st.download_button(
                        label="Download batch results (CSV)",
                        data=out_df.to_csv(index=False).encode("utf-8"),
                        file_name="absa_batch_predictions.csv",
                        mime="text/csv",
                        use_container_width=True,
                    )


if __name__ == "__main__":
    main()
