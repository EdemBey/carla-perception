"""
analytics.py - Generates analytical dashboard for the collected dataset.
"""

from __future__ import annotations

import logging
from pathlib import Path
from collections import Counter

import matplotlib.pyplot as plt
import seaborn as sns

logger = logging.getLogger(__name__)

def generate_dashboard(output_dir: str | Path, stats: dict) -> None:
    """Generates and saves a PNG dashboard with dataset statistics."""
    try:
        output_dir = Path(output_dir)
        
        # Set up seaborn style
        sns.set_theme(style="whitegrid")
        
        fig = plt.figure(figsize=(15, 10))
        fig.suptitle("CARLA Dataset Analytics", fontsize=20, fontweight='bold')
        
        # 1. Class Distribution (Pie Chart)
        ax1 = plt.subplot(2, 2, 1)
        class_counts = stats.get("class_counts", {})
        if class_counts:
            labels = list(class_counts.keys())
            sizes = list(class_counts.values())
            ax1.pie(sizes, labels=labels, autopct='%1.1f%%', startangle=90, colors=sns.color_palette("pastel"))
            ax1.set_title("Class Distribution")
        else:
            ax1.text(0.5, 0.5, 'No Data', ha='center', va='center')
            ax1.axis('off')
            
        # 2. Dataset Split (Bar Chart)
        ax2 = plt.subplot(2, 2, 2)
        splits = ["Train", "Validation", "Empty"]
        counts = [
            stats.get("train_frames", 0), 
            stats.get("val_frames", 0),
            stats.get("empty_frames", 0)
        ]
        sns.barplot(x=splits, y=counts, ax=ax2, hue=splits, palette="viridis", legend=False)
        ax2.set_title("Frames by Split")
        ax2.set_ylabel("Number of Frames")
        
        # 3. Text summary
        ax3 = plt.subplot(2, 1, 2)
        ax3.axis('off')
        summary_text = (
            f"Total Frames: {stats.get('total_frames', 0)}\n"
            f"Train Frames: {stats.get('train_frames', 0)}\n"
            f"Validation Frames: {stats.get('val_frames', 0)}\n"
            f"Empty Frames: {stats.get('empty_frames', 0)}\n\n"
            f"Total Objects: {sum(class_counts.values())}"
        )
        ax3.text(0.5, 0.5, summary_text, ha='center', va='center', fontsize=16, 
                 bbox=dict(facecolor='white', alpha=0.8, boxstyle='round,pad=1'))
        
        plt.tight_layout(rect=[0, 0.03, 1, 0.95])
        
        # Save to disk
        out_path = output_dir / "dataset_analytics.png"
        plt.savefig(str(out_path), dpi=300, bbox_inches='tight')
        plt.close(fig)
        
        logger.info("✅ Dataset dashboard saved to %s", out_path)
        
    except Exception as e:
        logger.error("Failed to generate analytics dashboard: %s", e)
