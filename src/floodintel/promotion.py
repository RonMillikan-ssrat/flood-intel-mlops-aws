"""When does a challenger model replace the champion?

Rule: promote only if the *lower* end of the paired 95% bootstrap interval of
IoU(challenger) - IoU(champion), resampling test chips, is above `min_gain` (default 0).

Why not "higher point estimate wins": in phase 3, two U-Nets that differ only in random seed
scored 0.5684 and 0.5644 test IoU, a gap of 0.004 with a 95% interval of -0.019 to +0.009.
Differences that size are chip-to-chip noise on 90 test chips; a point-estimate rule would
still act on them, and the champion would change with no real improvement. Requiring the
interval to clear `min_gain` means the gain is larger than that noise.

Before any comparison, the challenger must pass the model smoke test (`floodintel.modelcheck`):
a model with a broken contract or no sense of dark-is-water is not promoted, however it scores.
`model_check` is "passed", "failed" or "skipped" (skipping is allowed and recorded).

Caveat, recorded rather than hidden: every promotion decision looks at the test split, so after
many decisions the test IoU of the current champion is optimistically biased. The number to
quote for a champion is the one from the evaluation that promoted it, not a fresh claim of
held-out performance.
"""

from __future__ import annotations

from dataclasses import dataclass

from floodintel.metrics import BootstrapResult


@dataclass(frozen=True)
class PromotionDecision:
    challenger: str
    champion: str | None
    promoted: bool
    reason: str
    split: str
    iou_challenger: float | None = None
    iou_champion: float | None = None
    diff: float | None = None
    diff_ci95: tuple[float, float] | None = None
    min_gain: float = 0.0
    dry_run: bool = False
    model_check: str = "skipped"  # passed | failed | skipped


def decide(
    challenger: str,
    champion: str | None,
    comparison: tuple[float, float, BootstrapResult] | None,
    split: str = "test",
    min_gain: float = 0.0,
    dry_run: bool = False,
    model_check: str = "skipped",
    failed_checks: tuple[str, ...] = (),
) -> PromotionDecision:
    """`comparison` = (IoU challenger, IoU champion, bootstrap of the difference)."""
    if model_check not in ("passed", "failed", "skipped"):
        raise ValueError(f"model_check must be passed, failed or skipped, not {model_check!r}")

    def no_comparison(promoted: bool, reason: str) -> PromotionDecision:
        return PromotionDecision(
            challenger,
            champion,
            promoted,
            reason,
            split,
            min_gain=min_gain,
            dry_run=dry_run,
            model_check=model_check,
        )

    if model_check == "failed":
        return no_comparison(False, "model check failed: " + ", ".join(failed_checks or ("?",)))
    if champion is None:
        return no_comparison(True, "no champion yet")
    if champion == challenger:
        return no_comparison(False, "challenger is already champion")
    if comparison is None:
        raise ValueError("a comparison is needed when there is a champion")
    iou_c, iou_p, boot = comparison
    promoted = boot.ci_low > min_gain
    reason = (
        f"gain {boot.diff:+.4f}, 95% interval [{boot.ci_low:+.4f}, {boot.ci_high:+.4f}] "
        + ("is above" if promoted else "does not clear")
        + f" min_gain {min_gain:+.4f}"
    )
    return PromotionDecision(
        challenger,
        champion,
        promoted,
        reason,
        split,
        iou_challenger=iou_c,
        iou_champion=iou_p,
        diff=boot.diff,
        diff_ci95=(boot.ci_low, boot.ci_high),
        min_gain=min_gain,
        dry_run=dry_run,
        model_check=model_check,
    )
