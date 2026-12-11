"""Create architecture, measured parameter inventory and actual training plots."""

import ast
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import torch
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from morphmamba.models.network import VARIANTS, ModelConfig, MorphMamba
from morphmamba.utils.reproducibility import save_json

ROOT = Path(__file__).resolve().parents[2]


def architecture() -> None:
    fig, ax = plt.subplots(figsize=(14, 6), facecolor="white")
    ax.set(xlim=(0, 14), ylim=(0, 6))
    ax.axis("off")
    boxes = [
        (0.1, 2.5, "RGB image\nH × W"),
        (2.2, 2.5, "1. Hierarchical\nembedding"),
        (4.3, 4.3, "2. Shared\nmorphology (7)"),
        (4.3, 2.5, "3. Guided\nconvolution"),
        (4.3, 0.7, "4. Selective SSM\n8 independent scans"),
        (7.1, 2.5, "5. Feature\nfusion"),
        (9.3, 2.5, "6. Hierarchical\ndecoder + skips"),
        (11.5, 2.5, "7. Boundary\nrefinement"),
    ]
    for x, y, title in boxes:
        box = FancyBboxPatch(
            (x, y), 1.8, 1.0, boxstyle="round,pad=0.08", facecolor="#e8f0fa", edgecolor="#245d93", linewidth=1.3
        )
        ax.add_patch(box)
        ax.text(x + 0.9, y + 0.5, title, ha="center", va="center", fontsize=10, color="#15345a")
    for a, b in [
        ((1.9, 3), (2.2, 3)),
        ((4, 3), (4.3, 3)),
        ((4, 3), (4.3, 4.8)),
        ((4, 3), (4.3, 1.2)),
        ((5.2, 4.3), (5.2, 3.5)),
        ((6.1, 3), (7.1, 3)),
        ((6.1, 1.2), (7.1, 2.7)),
        ((8.9, 3), (9.3, 3)),
        ((11.1, 3), (11.5, 3)),
    ]:
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=12, color="#4a6887"))
    ax.plot([6.1, 6.6, 6.6, 5.8], [4.8, 4.8, 1.9, 1.9], color="#4a6887", linewidth=1.2)
    ax.add_patch(FancyArrowPatch((5.8, 1.9), (5.8, 1.7), arrowstyle="-|>", mutation_scale=12, color="#4a6887"))
    ax.text(
        0.3,
        5.7,
        "MorphMamba · image-derived geometry guides local and recurrent features",
        fontsize=16,
        weight="bold",
        color="#15345a",
    )
    ax.text(
        0.3,
        0.1,
        "Reference implementation · stage widths 64 / 128 / 256 / 512 · depths 1 / 2 / 2 / 2 · state dimension 16",
        fontsize=11,
    )
    fig.tight_layout()
    for suffix in ("png", "svg"):
        fig.savefig(ROOT / "results/figures" / f"architecture.{suffix}", dpi=170, bbox_inches="tight")
    plt.close(fig)


def parameters() -> None:
    torch.set_num_threads(2)
    records = []
    for variant in VARIANTS:
        model = MorphMamba(ModelConfig(variant=variant))
        model(torch.randn(1, 3, 64, 64))["logits"].mean().backward()
        records.append(
            {
                "variant": variant,
                "total_parameters": sum(p.numel() for p in model.parameters()),
                "gradient_connected_parameters": sum(p.numel() for p in model.parameters() if p.grad is not None),
                "same_widths_depths_state_directions": True,
                "equal_parameter_budget": False,
                "fixture": "64x64 logits backward; morphology shared decoder present in every variant",
            }
        )
    save_json(ROOT / "reports/verification/variant_parameters.json", {"variants": records})
    pd.DataFrame(records).to_csv(ROOT / "results/tables/variant_parameters.csv", index=False)


def curves() -> None:
    for dataset in ("CRACK500", "DeepCrack537", "CFD"):
        source = ROOT / "experiments" / dataset / "smoke_seed42/epochs.jsonl"
        if not source.exists():
            continue
        frame = pd.read_json(source, lines=True)
        fig, ax = plt.subplots(figsize=(7.5, 4))
        ax.plot(frame["epoch"], frame["loss"], label="Joint objective")
        ax.set(xlabel="Completed epoch", ylabel="Loss", title=f"{dataset}: two-crop reduced-model overfit check")
        ax.grid(alpha=0.2)
        ax.legend()
        fig.tight_layout()
        fig.savefig(ROOT / "results/curves" / f"{dataset}_smoke_loss.png", dpi=160)
        plt.close(fig)


def symbols() -> None:
    locations = {}
    for path in (ROOT / "morphmamba").rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
                locations[f"{path.relative_to(ROOT).as_posix()}:{node.name}"] = node.lineno
    save_json(ROOT / "reports/audits/symbol_locations.json", locations)


if __name__ == "__main__":
    architecture()
    parameters()
    curves()
    symbols()
