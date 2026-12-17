"""Generate publication-ready figures from already computed run metrics."""
def render(report, directory):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def save(fig, name):
        fig.tight_layout()
        fig.savefig(directory / f"{name}.png", dpi=160)
        plt.close(fig)

    classification = report["classification"]
    for kind in ("roc", "pr", "threshold_sweep"):
        fig, ax = plt.subplots(figsize=(6.5, 4.2))
        for label, result in (("Primary", classification),
                              ("Include invalid geometry", report["invalid_sensitivity"]["classification"])):
            rows = result["sweep"]
            if kind == "roc" and result["roc_auc"] is not None:
                ax.plot([1-r["specificity"] for r in rows], [r["sensitivity"] for r in rows],
                        label=f"{label} (AUC {result['roc_auc']:.3f})")
            if kind == "pr" and result["average_precision"] is not None:
                ax.step([r["sensitivity"] for r in rows], [r["precision"] if r["precision"] is not None else 1
                        for r in rows], where="pre", label=f"{label} (AP {result['average_precision']:.3f})")
            if kind == "threshold_sweep":
                rows = [r for r in rows if r["threshold"] is not None]
                for metric in ("sensitivity", "specificity", "f1"):
                    values = [(r["threshold"], r[metric]) for r in rows if r[metric] is not None]
                    if values:
                        x, y = zip(*values)
                        ax.step(x, y, where="pre", linestyle="-" if label == "Primary" else "--",
                                label=f"{label} {metric}")
        if kind == "roc":
            ax.plot([0, 1], [0, 1], ":", color="gray")
            ax.set(xlabel="False positive rate", ylabel="True positive rate")
        elif kind == "pr":
            if classification["prevalence"] is not None:
                ax.axhline(classification["prevalence"], ls=":", color="gray", label="Prevalence")
            ax.set(xlabel="Recall", ylabel="Precision")
        else:
            ax.set(xlabel="Detection confidence cutoff", ylabel="Image-level metric")
        point = classification["operating_point"]
        if point:
            if kind == "threshold_sweep":
                ax.axvline(point["threshold"], color="black", linestyle=":", label="Frozen threshold")
            elif kind == "roc" and point["specificity"] is not None and point["sensitivity"] is not None:
                ax.scatter(1-point["specificity"], point["sensitivity"], color="black", label="Frozen threshold")
            elif kind == "pr" and point["precision"] is not None and point["sensitivity"] is not None:
                ax.scatter(point["sensitivity"], point["precision"], color="black", label="Frozen threshold")
        ax.set(xlim=(0, 1), ylim=(0, 1.02), title=report["run"]["release"])
        if ax.get_legend_handles_labels()[0]:
            ax.legend(fontsize=8)
        save(fig, kind)

    if classification["operating_point"]:
        fig, ax = plt.subplots(figsize=(4.5, 4))
        point = classification["operating_point"]
        matrix = [[point["tn"], point["fp"]], [point["fn"], point["tp"]]]
        ax.imshow(matrix, cmap="Blues")
        for y, row in enumerate(matrix):
            for x, value in enumerate(row):
                ax.text(x, y, str(value), ha="center", va="center",
                        color="white" if value and value > max(map(max, matrix))/2 else "black")
        ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["Negative", "Positive"],
               yticklabels=["Negative", "Positive"], xlabel="Predicted", ylabel="Actual",
               title=f"Frozen cutoff {point['threshold']:.4g}")
        save(fig, "confusion_matrix")

    if report["localization_sweep"]:
        fig, ax = plt.subplots(figsize=(6.5, 4.2))
        for metric in ("precision_50", "recall_50", "recall_75", "f1_50"):
            rows = [r for r in report["localization_sweep"] if r[metric] is not None]
            ax.step([r["threshold"] for r in rows], [r[metric] for r in rows], where="pre", label=metric)
        ax.set(xlabel="Detection confidence cutoff", ylabel="Object-level metric",
               xlim=(0, 1), ylim=(0, 1.02))
        ax.legend()
        save(fig, "localization_sweep")

    if report["source_groups"]:
        fig, ax = plt.subplots(figsize=(6.5, 4.2))
        groups = report["source_groups"]
        for key, title in (("roc_auc", "Image ROC-AUC"), ("average_precision", "Image AP"),
                           ("ap50", "COCO AP50")):
            vals = [(name, m.get(key)) for name, m in groups.items() if m.get(key) is not None]
            if vals:
                ax.scatter(*zip(*vals), label=title)
        ax.set(xlabel="Cijevi source group", ylabel="Metric", ylim=(0, 1.02))
        if ax.get_legend_handles_labels()[0]:
            ax.legend()
        save(fig, "source_groups")

    if report["temporal"]:
        fig, ax = plt.subplots(figsize=(9, 4))
        timeline = report["temporal"]["timeline"]
        t = [r["timestamp_seconds"] for r in timeline]
        ax.plot(t, [r["confidence"] for r in timeline], label="Image confidence")
        ax.plot(t, [r["best_iou"] for r in timeline], alpha=.75, label="Best IoU")
        for event in report["temporal"]["ground_truth_events"]:
            fps = report["temporal"]["fps"]
            ax.axvspan(event["start_frame"]/fps, (event["end_frame"]+1)/fps, alpha=.15, color="gray")
        if classification["operating_point"]:
            ax.axhline(classification["operating_point"]["threshold"], ls=":", color="black", label="Frozen cutoff")
        ax.set(xlabel="Recording time (s)", ylabel="Confidence / IoU", ylim=(0, 1.02))
        ax.legend()
        save(fig, "temporal")
