"""Offline MorphMamba research workbench. Run using run_app.py."""

import io
import json
import subprocess
import sys
import uuid
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from morphmamba.datasets.data import DATASETS, load_manifest, read_mask
from morphmamba.inference.predict import export_prediction, load_checkpoint, overlay_image, predict_image, predict_video

TITLE = "MorphMamba: Morphology-Guided Convolutional and Selective State Space Modeling for Pavement Crack Segmentation"
st.set_page_config(page_title="MorphMamba Research Workbench", page_icon="🛣️", layout="wide")
torch.set_num_threads(4)
st.markdown(
    """<style>
 .stApp {background: #f6f8fc;} [data-testid="stSidebar"] {background: #e9eef7;}
 h1,h2,h3 {color:#15345a;} [data-testid="stMetric"] {background:white;padding:1rem;border-radius:12px;}
 </style>""",
    unsafe_allow_html=True,
)
st.sidebar.title("MorphMamba")
st.sidebar.caption("Pavement perception research")
page = st.sidebar.radio(
    "Workspace", ["Overview", "Images & morphology", "Video", "Datasets", "Experiments", "Results", "Release"]
)
st.sidebar.divider()
st.sidebar.caption("Muhammad Awais · v0.1.0")
st.sidebar.caption("Local files and computation. No vehicle control.")


def json_file(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def checkpoints() -> list[Path]:
    return sorted((ROOT / "checkpoints").rglob("best.pt")) + sorted((ROOT / "experiments").rglob("best.pt"))


@st.cache_resource
def cached_model(path: str, mtime: float, device: str):
    return load_checkpoint(Path(path), device)


def model_controls():
    available = checkpoints()
    if not available:
        st.info("No checkpoint is available yet. Train and validate a model in Experiments before running inference.")
        return None
    chosen = st.selectbox("Local checkpoint", available, format_func=lambda p: str(p.relative_to(ROOT)))
    device = st.selectbox("Compute device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
    model, metadata = cached_model(str(chosen), chosen.stat().st_mtime, device)
    st.caption(f"Checkpoint status: {metadata.get('status', 'unverified')} · epoch {metadata.get('epoch', 'unknown')}")
    if metadata.get("status") == "SMOKE ONLY":
        st.warning(
            "This checkpoint was trained on two crops for a software test. It is not suitable for pavement assessment."
        )
    threshold = st.slider("Crack probability threshold", 0.0, 1.0, float(metadata.get("threshold", 0.5)), 0.01)
    tile = st.selectbox("Tile size (pixels)", [64, 128, 256, 512], index=3)
    return model, metadata, device, threshold, tile, chosen


def overview() -> None:
    st.title("Pavement cracks, from image to geometry")
    st.markdown(TITLE)
    st.info(
        "Research perception software. This application is not certified for autonomous driving or vehicle control."
    )
    a, b, c = st.columns(3)
    a.metric("Dataset manifests", len(list((ROOT / "data/manifests").glob("*.csv"))))
    b.metric("Local checkpoints", len(checkpoints()))
    c.metric("Compute", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")
    st.subheader("Verification and research status")
    records = []
    for path in (ROOT / "reports/verification").glob("full_model*.json"):
        record = json_file(path)
        records.append(
            {
                "Device": record["device"],
                "Input": str(record["input_shape"]),
                "Full model": record["full_benchmark_configuration"],
                "Finite backward": record["passed"],
                "Parameters": record["total_parameters"],
                "Seconds": round(record["elapsed_seconds_forward_and_backward"], 2),
            }
        )
    if records:
        st.dataframe(pd.DataFrame(records), hide_index=True)
    st.caption("Numerical fixtures verify implementation. They do not establish segmentation accuracy.")
    st.subheader("Seven components")
    st.markdown(
        "Hierarchical embedding → shared morphology → guided convolution and selective SSM → feature fusion → hierarchical decoder → boundary refinement."
    )
    st.markdown(
        "Use **Images & morphology** to inspect an image, **Datasets** to review splits, and **Experiments** to train or resume."
    )


def images() -> None:
    st.title("Image inference & morphology")
    controls = model_controls()
    if controls is None:
        return
    model, metadata, device, threshold, tile, chosen = controls
    files = st.file_uploader(
        "Pavement images", type=["jpg", "jpeg", "png", "bmp", "tif", "tiff"], accept_multiple_files=True
    )
    truth_file = st.file_uploader(
        "Optional ground truth for the first image (white = crack)", type=["png", "bmp", "tif"]
    )
    if files and st.button("Run segmentation", type="primary"):
        run = ROOT / "results/overlays" / (datetime.now().strftime("%Y%m%d_%H%M%S_") + uuid.uuid4().hex[:8])
        run.mkdir(parents=True)
        progress = st.progress(0.0)
        for index, file in enumerate(files):
            image = Image.open(file).convert("RGB")
            with st.spinner(f"Processing {file.name}"):
                prediction = predict_image(model, image, device, tile, min(64, tile // 4))
            destination = run / f"image_{index:04d}"
            export_prediction(image, prediction, destination, threshold, {**metadata, "checkpoint": chosen.name})
            if index == 0:
                st.session_state["prediction"] = (np.asarray(image), prediction, str(run))
            progress.progress((index + 1) / len(files))
        st.success(f"Saved {len(files)} prediction(s).")
    if "prediction" in st.session_state:
        rgb, prediction, directory = st.session_state["prediction"]
        image = Image.fromarray(rgb)
        left, right = st.columns(2)
        left.image(image, caption="Input · original resolution")
        right.image(overlay_image(image, prediction["probability"] >= threshold), caption="Predicted crack overlay")
        st.image(prediction["probability"], caption="Crack probability", clamp=True)
        if truth_file:
            truth = Image.open(truth_file).convert("L")
            if truth.size == image.size:
                st.image(truth, caption="Supplied ground truth · white = crack")
            else:
                st.error("Ground truth dimensions do not match; it was not resized.")
        st.subheader("Predicted morphology")
        descriptor = st.selectbox(
            "Descriptor",
            ["Occupancy", "Axial orientation", "Curvature", "Width proxy (pixels)", "Junction", "Reliability"],
        )
        g = prediction["morphology"]
        if descriptor == "Axial orientation":
            from matplotlib import colormaps

            angle = (np.arctan2(g[2], g[1]) / (2 * np.pi)) % 1
            visual = colormaps["hsv"](angle)[..., :3]
            visual *= g[6, ..., None]
            st.image(visual, caption="Axial angle · brightness weighted by reliability")
        else:
            channel = {"Occupancy": 0, "Curvature": 3, "Width proxy (pixels)": 4, "Junction": 5, "Reliability": 6}[
                descriptor
            ]
            value = g[channel] * (32 if channel == 4 else 1)
            st.caption(f"Range: {float(value.min()):.3f} – {float(value.max()):.3f}. Width is an image-space proxy.")
            st.image(value / 32 if channel == 4 else value, clamp=True)
        archive = io.BytesIO()
        with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as package:
            for path in Path(directory).rglob("*"):
                if path.is_file():
                    package.write(path, str(path.relative_to(directory)))
        st.download_button(
            "Download masks, overlays & metadata", archive.getvalue(), "morphmamba_predictions.zip", "application/zip"
        )


def video() -> None:
    st.title("Video inference")
    controls = model_controls()
    if controls is None:
        return
    model, metadata, device, threshold, tile, _ = controls
    file = st.file_uploader("Local video", type=["mp4", "avi", "mov"])
    stride = st.number_input("Process every Nth frame", min_value=1, value=1)
    st.caption(
        "Frames are processed one at a time. Output is a silent MP4; sampled output FPS preserves source duration."
    )
    if file and st.button("Process video", type="primary"):
        run = ROOT / "results/overlays" / f"video_{uuid.uuid4().hex[:10]}"
        run.mkdir(parents=True)
        source = run / "input.mp4"
        source.write_bytes(file.getbuffer())
        progress = st.progress(0.0)
        result = predict_video(
            model, source, run / "annotated.mp4", device, threshold, int(stride), tile, progress.progress
        )
        st.success(f"Processed {result['processed_frames']} frames.")
        st.video(str(run / "annotated.mp4"))
        st.download_button("Download annotated MP4", (run / "annotated.mp4").read_bytes(), "annotated.mp4")
        st.download_button("Download frame measurements", (run / "annotated.csv").read_bytes(), "frames.csv")


def datasets() -> None:
    st.title("Dataset explorer")
    dataset = st.selectbox("Dataset", DATASETS)
    report = json_file(ROOT / "reports/dataset_cards" / f"{dataset}_audit.json")
    st.json({k: v for k, v in report.items() if k != "annotations"})
    manifest = ROOT / "data/manifests" / f"{dataset}.csv"
    if manifest.exists():
        rows = load_manifest(manifest)
        split = st.selectbox("Split", ["train", "val", "test"])
        rows = [row for row in rows if row["split"] == split]
        if rows:
            index = st.slider("Example", 0, max(0, len(rows) - 1), 0) if len(rows) > 1 else 0
            row = rows[index]
            left, right = st.columns(2)
            left.image(Image.open(row["image_path"]), caption=f"{dataset}/{split}/{row['original_id']}")
            mask = read_mask(
                Path(row["mask_path"]), row["foreground"], int(row["threshold"]) if row.get("threshold") else None
            )
            right.image(mask.astype(np.uint8) * 255, caption="Ground truth · white = crack")
            st.json(row)
    else:
        st.info("Dataset manifest not prepared yet.")


def experiments() -> None:
    st.title("Training & experiment monitor")
    comparison = json_file(ROOT / "reports/training/model_comparison_status.json")
    comparison_active = False
    if comparison:
        st.subheader("All-model comparison training")
        st.write(f"Status: {comparison['status']} · {comparison['total_runs']} runs · seed 42 · target 150 epochs each")
        st.caption(
            "The three-hour limit was extended by the user. Models share audited splits and fixed comparison images; MorphMamba is the final image column."
        )
        if comparison.get("heartbeat_utc"):
            comparison_active = (
                comparison["status"] == "RUNNING"
                and (datetime.now(timezone.utc) - datetime.fromisoformat(comparison["heartbeat_utc"])).total_seconds()
                < 120
            )
        for lane, active in comparison.get("active", {}).items():
            st.write(f"{lane}: {active['model_id']} · {active['dataset']} · {active['stage']}")
            if active.get("output"):
                st.json(json_file(ROOT / active["output"] / "progress.json"), expanded=False)
        st.dataframe(pd.DataFrame(comparison.get("runs", [])), hide_index=True)
        if comparison.get("errors") or comparison.get("export_errors"):
            st.error("A comparison stage needs review. Completed checkpoints are preserved.")
            st.json({"training": comparison.get("errors"), "images": comparison.get("export_errors")})
        st.button("Refresh comparison progress")
        st.divider()
    full_run = {} if comparison else json_file(ROOT / "reports/training/full_benchmark_status.json")
    if full_run:
        st.subheader("Full MorphMamba benchmark workflow")
        st.write(f"Status: {full_run.get('status')} · 7,618,069 parameters · 512×512 · FP32")
        active = full_run.get("active")
        if active:
            progress = json_file(ROOT / active["output"] / "progress.json")
            st.write(f"Dataset: {active['dataset']} · Stage: {active['stage'].replace('_', ' ')}")
            left, right = st.columns(2)
            left.metric(
                "Completed epochs in this stage",
                progress.get("completed_epochs", 0),
                help=f"Target: {progress.get('target_epochs', 'preparing')}",
            )
            right.metric(
                "Completed batches in current epoch",
                progress.get("completed_batches", 0),
                help=f"Batches per epoch: {progress.get('batches_per_epoch', 'preparing')}",
            )
            st.caption(
                "The subset overfit check precedes full-data training. Test metrics appear after full training and evaluation."
            )
            st.json(progress)
            log_path = ROOT / active["log"]
            if log_path.exists():
                st.code(log_path.read_text(encoding="utf-8", errors="replace")[-5000:])
        if full_run.get("errors"):
            st.error("A workflow stage failed; review its saved error and log before resuming.")
            st.json(full_run["errors"])
        st.button("Refresh full workflow status")
        st.divider()
    st.caption(
        "Training runs locally. Full runs require a passing real-data subset overfit check. Keep this session open to supervise launched jobs."
    )
    dataset = st.selectbox("Dataset", DATASETS)
    config = st.selectbox("Configuration", ["configs/training/default.json", "configs/training/smoke.json"])
    overfit = st.checkbox("Subset overfit verification", value=True)
    seed = st.selectbox("Seed", [42, 123, 2026])
    device = st.selectbox("Training device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
    resume_options = [None] + sorted((ROOT / "experiments").rglob("latest.pt"))
    resume = st.selectbox(
        "Resume checkpoint", resume_options, format_func=lambda p: str(p.relative_to(ROOT)) if p else "New run"
    )
    job = st.session_state.get("training_job")
    running = bool(job and job["process"].poll() is None)
    if comparison_active:
        st.info(
            "The comparison supervisor is using the local training devices. Manual launch becomes available when that run stops."
        )
    if st.button("Launch training", disabled=running or comparison_active, type="primary"):
        output = resume.parent if resume else ROOT / "experiments" / dataset / f"seed{seed}_{uuid.uuid4().hex[:8]}"
        log_path = ROOT / "logs/training" / f"{output.name}.log"
        command = [
            sys.executable,
            "-u",
            "-m",
            "morphmamba.cli",
            "train",
            "--manifest",
            f"data/manifests/{dataset}.csv",
            "--dataset",
            dataset,
            "--seed",
            str(seed),
            "--device",
            device,
            "--config",
            config,
            "--output",
            str(output),
        ]
        if overfit:
            command.append("--overfit")
        if resume:
            command += ["--resume", str(resume)]
        with log_path.open("w", encoding="utf-8") as handle:
            process = subprocess.Popen(
                command,
                cwd=ROOT,
                stdout=handle,
                stderr=subprocess.STDOUT,  # nosec B603
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        st.session_state["training_job"] = {"process": process, "log": log_path, "output": output}
        st.rerun()
    if job:
        process = job["process"]
        st.write(f"PID {process.pid} · {'RUNNING' if process.poll() is None else f'EXIT {process.returncode}'}")
        st.code(
            job["log"].read_text(encoding="utf-8", errors="replace")[-12000:] if job["log"].exists() else "Starting..."
        )
        confirmed = st.checkbox("Confirm stopping this training process")
        if st.button("Stop training", disabled=not running or not confirmed):
            process.terminate()
            st.warning("Stop requested. The last completed epoch checkpoint can be resumed.")
        st.button("Refresh job status")
    histories = sorted([*(ROOT / "experiments").rglob("epochs.jsonl"), *(ROOT / "checkpoints").rglob("epochs.jsonl")])
    if histories:
        chosen = st.selectbox("Epoch log", histories, format_func=lambda p: str(p.relative_to(ROOT)))
        frame = pd.read_json(chosen, lines=True)
        columns = [
            name
            for name in ("loss", "seg", "morph", "boundary", "skeleton", "topology", "seg_bce_dice")
            if name in frame
        ]
        st.line_chart(frame.set_index("epoch")[columns])
        st.dataframe(frame, hide_index=True)


def results() -> None:
    st.title("Results hub")
    comparison = json_file(ROOT / "reports/training/model_comparison_status.json")
    if comparison:
        st.subheader("All models: training and held-out evaluation")
        frame = pd.DataFrame(comparison.get("runs", []))
        st.dataframe(frame, hide_index=True)
        st.download_button("Download current all-model progress", frame.to_csv(index=False), "all_model_progress.csv")
        st.subheader("Same test images, MorphMamba last")
        group = st.selectbox(
            "Comparison figure",
            [
                "original_color",
                "enhanced_overlays",
                "available_models",
                "published_baselines",
                "ablations",
                "all_models",
            ],
            format_func=lambda value: {
                "original_color": "Detections on original photos",
                "enhanced_overlays": "Enhanced overlays",
                "available_models": "Available models",
                "published_baselines": "Baselines and MorphMamba",
                "ablations": "Ablations",
                "all_models": "All models",
            }[value],
        )
        st.caption(
            "Figures identify completed training epochs. Pending columns have no predictions. Interim figures are not completed benchmark results."
        )
        for dataset in ("CRACK500", "DeepCrack537", "CFD"):
            directory = ROOT / f"results/qualitative/model_comparisons/{dataset}"
            if group in ("original_color", "enhanced_overlays"):
                prefix = "original_color" if group == "original_color" else "enhanced"
                previews = sorted(p for p in directory.glob(f"{prefix}_case_*.png") if not p.stem.endswith(".pending"))
            else:
                preview = directory / f"{group}_comparison.png"
                previews = [preview] if preview.exists() else []
            with st.expander(dataset, expanded=True):
                if previews:
                    for preview in previews:
                        st.image(str(preview))
                else:
                    st.info(f"{dataset}: waiting for a complete full-data epoch and its prediction export.")
    pending = ROOT / "results/tables/full_morphmamba_test_comparison.csv"
    if pending.exists() and not comparison:
        st.subheader("Full MorphMamba: held-out test results")
        st.dataframe(pd.read_csv(pending), hide_index=True)
    paths = sorted((ROOT / "results").rglob("metrics.json"))
    if not paths:
        st.info("No completed held-out evaluation report is available yet. See Experiments for the running workflow.")
        return
    summaries = []
    for path in paths:
        report = json_file(path)
        summaries.append(
            {
                "model": report["checkpoint_metadata"].get(
                    "model_id",
                    "MorphMamba " + report["checkpoint_metadata"].get("model_config", {}).get("variant", "full"),
                ),
                "dataset": report["dataset"],
                "split": report["split"],
                "images": report["images"],
                **report["micro"],
                "status": report["checkpoint_metadata"].get("status", "unknown"),
            }
        )
    frame = pd.DataFrame(summaries)
    st.dataframe(frame, hide_index=True)
    st.download_button("Download comparison CSV", frame.to_csv(index=False), "results.csv")
    chosen = st.selectbox("Evaluation report", paths, format_func=lambda p: str(p.relative_to(ROOT)))
    st.json(json_file(chosen))
    if chosen.with_name("evaluation.png").exists():
        st.image(str(chosen.with_name("evaluation.png")))


def release() -> None:
    st.title("Software release")
    st.markdown("[GitHub repository](https://github.com/Awaisjd266/MorphMamba)")
    for name in ("github_sync.json", "status.json", "zenodo_upload.json"):
        value = json_file(ROOT / "reports/release" / name)
        if value:
            st.subheader(name.replace("_", " ").removesuffix(".json"))
            st.json(value)
    st.caption("Zenodo publication is a separate reviewed action. This dashboard has no Publish control.")
    for path in (ROOT / "release/archives").glob("*.zip"):
        st.download_button(f"Download {path.name}", path.read_bytes(), path.name, "application/zip")


try:
    {
        "Overview": overview,
        "Images & morphology": images,
        "Video": video,
        "Datasets": datasets,
        "Experiments": experiments,
        "Results": results,
        "Release": release,
    }[page]()
except (ValueError, OSError, RuntimeError, KeyError) as error:
    st.error(str(error))
    st.caption("Operation failed. Review the selected files/configuration and local logs.")
