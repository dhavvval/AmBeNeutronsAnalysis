"""
One-shot pipeline orchestrators. Called by `ambe pipeline <name> --config ...`.

Each orchestrator runs the full DAG for one workflow:
  - pipeline data  : data ROOT -> candidates -> plots
(`pipeline mc`, the processor + OPTICS-trainer driver, is on the archive branch.)
"""

from __future__ import annotations

from typing import Iterable, Optional

from .context import RunContext


def run_data(ctx: RunContext, argv: Optional[Iterable[str]] = None):
    """Full data pipeline: (processor -> basic + combined + heatmap).

    Individual stages can also be invoked on their own; this is just a driver.
    """
    # Stages imported lazily so a missing optional dep (e.g. pymc) only
    # breaks the stage that needs it, not the whole pipeline.
    from .data import processor as data_processor
    data_processor.run(ctx, argv)

    try:
        from .plots import basic as basic_plots
        basic_plots.run(ctx)
    except ImportError as e:
        print(f"[pipeline] plots.basic skipped: {e}")

    try:
        from .plots import combined as combined_plots
        combined_plots.run(ctx)
    except ImportError as e:
        print(f"[pipeline] plots.combined skipped: {e}")

    try:
        from .plots import heatmap as heatmap_plots
        heatmap_plots.run(ctx)
    except ImportError as e:
        print(f"[pipeline] plots.heatmap skipped: {e}")
