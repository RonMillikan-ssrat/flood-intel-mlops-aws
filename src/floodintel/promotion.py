"""When does a challenger model replace the champion?

Rule: promote only if the *lower* end of the paired 95% bootstrap interval of
IoU(challenger) - IoU(champion), resampling test chips, is above `min_gain` (default 0).

Why not "higher point estimate wins": in phase 3, two U-Nets that differ only in random seed
scored 0.5684 and 0.5644 test IoU, a gap of 0.004 with a 95% interval of -0.019 to +0.009.
Differences that size are chip-to-chip noise on 90 test chips; a point-estimate rule would
still act on them, and the champion would change with no real improvement. Requiring the
interval to clear `min_gain` means the gain is larger than that noise.

If either model was trained on ICEYE scenes, chips from Sentinel-1 cannot decide alone (ADR 0017).
Then both must hold:

- ICEYE test scenes: the interval of the IoU gain, resampling *scenes*, is above `min_gain`;
- Sen1Floods11 (the only flood labels there are): its interval is above `-max_flood_loss`, so a
  larger loss of flood skill is ruled out rather than merely not seen.

The owner can promote against the comparison with an override, which needs a reason and is recorded
as one. A failed model check cannot be overridden.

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

MAX_FLOOD_LOSS = 0.05  # IoU on Sen1Floods11; about the width that 90 test chips can resolve

Comparison = tuple[float, float, BootstrapResult]  # IoU challenger, IoU champion, difference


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
    # Set when ICEYE scenes were compared too; the fields above are then Sen1Floods11's.
    iceye_iou_challenger: float | None = None
    iceye_iou_champion: float | None = None
    iceye_diff: float | None = None
    iceye_diff_ci95: tuple[float, float] | None = None
    max_flood_loss: float | None = None
    override_reason: str | None = None  # promoted by the owner although the comparison said no


def decide(
    challenger: str,
    champion: str | None,
    comparison: Comparison | None,
    split: str = "test",
    min_gain: float = 0.0,
    dry_run: bool = False,
    model_check: str = "skipped",
    failed_checks: tuple[str, ...] = (),
    iceye: Comparison | None = None,
    max_flood_loss: float = MAX_FLOOD_LOSS,
    override_reason: str | None = None,
) -> PromotionDecision:
    """`comparison` is on Sen1Floods11 chips, `iceye` (if given) on ICEYE scenes."""
    if max_flood_loss < 0:
        raise ValueError("max_flood_loss must not be negative")
    if override_reason is not None and not override_reason.strip():
        raise ValueError("an override needs a reason")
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
    if iceye is None:
        promoted, reason = _clears(boot, min_gain, "gain", "min_gain")
    else:
        gain_ok, gain = _clears(iceye[2], min_gain, "ICEYE gain", "min_gain")
        flood_ok, flood = _clears(boot, -max_flood_loss, "Sen1Floods11 change", "-max_flood_loss")
        promoted, reason = gain_ok and flood_ok, f"{gain}; {flood}"
    overridden = override_reason if override_reason and not promoted else None
    if overridden:
        promoted, reason = True, f"override: {overridden} (the gate said no: {reason})"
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
        iceye_iou_challenger=iceye[0] if iceye else None,
        iceye_iou_champion=iceye[1] if iceye else None,
        iceye_diff=iceye[2].diff if iceye else None,
        iceye_diff_ci95=(iceye[2].ci_low, iceye[2].ci_high) if iceye else None,
        max_flood_loss=max_flood_loss if iceye else None,
        override_reason=overridden,
    )


def _clears(boot: BootstrapResult, bar: float, what: str, bar_name: str) -> tuple[bool, str]:
    ok = boot.ci_low > bar
    return ok, (
        f"{what} {boot.diff:+.4f}, 95% interval [{boot.ci_low:+.4f}, {boot.ci_high:+.4f}] "
        f"{'is above' if ok else 'does not clear'} {bar_name} {bar:+.4f}"
    )
