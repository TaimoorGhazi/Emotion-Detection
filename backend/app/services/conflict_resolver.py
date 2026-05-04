from app.models.schemas import ModelPrediction, ConflictResolutionResult
from app.services.contracts import ConflictResolverContract
from app.core.settings import settings

class MicroOnlyConflictResolver(ConflictResolverContract):
    def resolve(self, macro: ModelPrediction, micro: ModelPrediction) -> ConflictResolutionResult:
        if micro.status == "ok":
            return ConflictResolutionResult(
                final_label=micro.label,
                strategy="micro_only",
                reason="Micro-only mode enabled",
                macro_label=macro.label,
                micro_label=micro.label,
                macro_confidence=macro.confidence,
                micro_confidence=micro.confidence,
            )

        return ConflictResolutionResult(
            final_label=macro.label,
            strategy="micro_only",
            reason="Micro unavailable in micro-only mode; falling back to macro",
            macro_label=macro.label,
            micro_label=micro.label,
            macro_confidence=macro.confidence,
            micro_confidence=micro.confidence,
        )


class ConfidenceConflictResolver(ConflictResolverContract):
    def resolve(self, macro: ModelPrediction, micro: ModelPrediction) -> ConflictResolutionResult:
        if micro.status != "ok":
            return ConflictResolutionResult(
                final_label=macro.label,
                strategy="confidence",
                reason="Micro unavailable, falling back to macro",
                macro_label=macro.label,
                micro_label=micro.label,
                macro_confidence=macro.confidence,
                micro_confidence=micro.confidence,
            )

        if micro.confidence > macro.confidence:
            return ConflictResolutionResult(
                final_label=micro.label,
                strategy="confidence",
                reason="Micro confidence higher than macro",
                macro_label=macro.label,
                micro_label=micro.label,
                macro_confidence=macro.confidence,
                micro_confidence=micro.confidence,
            )

        return ConflictResolutionResult(
            final_label=macro.label,
            strategy="confidence",
            reason="Macro confidence higher or equal to micro",
            macro_label=macro.label,
            micro_label=micro.label,
            macro_confidence=macro.confidence,
            micro_confidence=micro.confidence,
        )


class WeightedConflictResolver(ConflictResolverContract):
    def __init__(self, macro_weight: float = 0.5, micro_weight: float = 0.5):
        self.macro_weight = macro_weight
        self.micro_weight = micro_weight

    def resolve(self, macro: ModelPrediction, micro: ModelPrediction) -> ConflictResolutionResult:
        if micro.status != "ok":
            return ConflictResolutionResult(
                final_label=macro.label,
                strategy="weighted",
                reason="Micro unavailable, falling back to macro",
                macro_label=macro.label,
                micro_label=micro.label,
                macro_confidence=macro.confidence,
                micro_confidence=micro.confidence,
            )

        macro_score = macro.confidence * self.macro_weight
        micro_score = micro.confidence * self.micro_weight

        if micro_score > macro_score:
            final_label = micro.label
            reason = "Weighted micro score higher"
        else:
            final_label = macro.label
            reason = "Weighted macro score higher or equal"

        return ConflictResolutionResult(
            final_label=final_label,
            strategy="weighted",
            reason=reason,
            macro_label=macro.label,
            micro_label=micro.label,
            macro_confidence=macro.confidence,
            micro_confidence=micro.confidence,
        )


# Mapping from micro labels to macro-level emotions
_POSITIVE_MACRO_EMOTIONS = {"happy", "surprise"}

# Minimum confidence (%) for 2nd macro emotion to be considered meaningful
_SECOND_MACRO_MIN_CONF = 12.0


def _negative_macro_emotions() -> set[str]:
    emotions = {"angry", "disgust", "fear", "sad", "sadness"}
    if settings.macro_drop_sad:
        emotions.discard("sad")
        emotions.discard("sadness")
    return emotions


def _sentiment_of(label: str) -> str:
    """Return 'positive', 'negative', or 'neutral' for a macro emotion."""
    lbl = label.lower()
    if lbl in _POSITIVE_MACRO_EMOTIONS:
        return "positive"
    if lbl in _negative_macro_emotions():
        return "negative"
    return "neutral"


class SmartWeightedConflictResolver(ConflictResolverContract):
    """Macro-primary weighted resolver with neutral override and label mapping.

    Rules:
    1. Macro is primary (macro_weight=0.6, micro_weight=0.4 by default).
    2. If macro's top label is 'neutral', blend non-neutral macro scores (50%)
       with micro scores mapped to macro labels (50%) and pick the top emotion.
    3. Map micro labels to macro-level emotions:
       - 'positive' → 'happy'
       - 'negative' → highest-confidence negative macro emotion
       - 'surprise' → 'surprise'
    """

    NEUTRAL_MACRO_SHARE = 0.60  # weight for non-neutral macro emotions
    NEUTRAL_MICRO_SHARE = 0.40  # weight for micro mapped emotions

    def __init__(self, macro_weight: float = 0.6, micro_weight: float = 0.4):
        self.macro_weight = macro_weight
        self.micro_weight = micro_weight

    def _map_micro_to_macro(self, micro: ModelPrediction, macro: ModelPrediction) -> str:
        """Convert a micro label to a macro-level emotion."""
        micro_label = micro.label.lower()

        if micro_label == "neutral":
            return "neutral"

        if micro_label == "positive":
            return "happy"

        if micro_label == "surprise":
            return "surprise"

        # micro_label == "negative": pick the most confident negative macro emotion
        if macro.scores:
            neg_scores = {k: v for k, v in macro.scores.items()
                         if k.lower() in _negative_macro_emotions()}
            if neg_scores:
                return max(neg_scores, key=lambda k: neg_scores[k])

        # Fallback if macro scores unavailable
        return "neutral"

    @staticmethod
    def _second_best_macro(macro: ModelPrediction) -> tuple[str, float]:
        """Return the 2nd-most-confident macro emotion (excluding neutral)."""
        if not macro.scores:
            return ("", 0.0)
        non_neutral = {k: float(v) for k, v in macro.scores.items()
                       if k.lower() != "neutral"}
        if not non_neutral:
            return ("", 0.0)
        sorted_emo = sorted(non_neutral.items(), key=lambda kv: kv[1], reverse=True)
        return sorted_emo[0]  # best non-neutral

    def resolve(self, macro: ModelPrediction, micro: ModelPrediction) -> ConflictResolutionResult:
        # If micro is unavailable, fall back to macro
        if micro.status != "ok":
            return ConflictResolutionResult(
                final_label=macro.label,
                strategy="smart_weighted",
                reason="Micro unavailable, falling back to macro",
                macro_label=macro.label,
                micro_label=micro.label,
                macro_confidence=macro.confidence,
                micro_confidence=micro.confidence,
            )

        # ── Rule 2: Neutral override — 50/50 blend of macro + micro ──
        if macro.label.lower() == "neutral":
            # Build blended scores across all non-neutral macro emotions
            blended: dict[str, float] = {}

            # (a) Non-neutral macro emotions — normalised then weighted 50%
            if macro.scores:
                non_neutral = {k: float(v) for k, v in macro.scores.items()
                               if k.lower() != "neutral"}
                nn_total = sum(non_neutral.values()) or 1.0
                for k, v in non_neutral.items():
                    blended[k] = (v / nn_total) * self.NEUTRAL_MACRO_SHARE

            # (b) Micro scores mapped to macro labels — weighted 50%
            if micro.scores:
                for micro_lbl, micro_val in micro.scores.items():
                    mapped = self._map_micro_to_macro(
                        ModelPrediction(label=micro_lbl, confidence=float(micro_val),
                                        scores=micro.scores, status="ok", provider="micro"),
                        macro,
                    )
                    blended[mapped] = blended.get(mapped, 0.0) + float(micro_val) * self.NEUTRAL_MICRO_SHARE

            if blended:
                top_label = max(blended, key=lambda k: blended[k])
                top_score = blended[top_label]
                detail = ", ".join(f"{k}={v:.3f}" for k, v in
                                   sorted(blended.items(), key=lambda kv: kv[1], reverse=True)[:3])
                return ConflictResolutionResult(
                    final_label=top_label,
                    strategy="smart_weighted",
                    reason=(
                        f"Neutral override: {int(self.NEUTRAL_MACRO_SHARE*100)}/{int(self.NEUTRAL_MICRO_SHARE*100)} blend → {top_label} ({top_score:.3f}); "
                        f"top: {detail}"
                    ),
                    macro_label=macro.label,
                    micro_label=micro.label,
                    macro_confidence=macro.confidence,
                    micro_confidence=micro.confidence,
                )

            # Fallback: just map micro to macro
            mapped_micro = self._map_micro_to_macro(micro, macro)
            return ConflictResolutionResult(
                final_label=mapped_micro,
                strategy="smart_weighted",
                reason=f"Neutral override: fallback to micro ({micro.label}→{mapped_micro})",
                macro_label=macro.label,
                micro_label=micro.label,
                macro_confidence=macro.confidence,
                micro_confidence=micro.confidence,
            )

        # Rule 1: Weighted comparison, macro primary
        macro_score = macro.confidence * self.macro_weight
        micro_score = micro.confidence * self.micro_weight

        if micro_score > macro_score:
            # Micro wins — map its label to a macro emotion
            mapped = self._map_micro_to_macro(micro, macro)
            return ConflictResolutionResult(
                final_label=mapped,
                strategy="smart_weighted",
                reason=f"Weighted micro score higher; micro ({micro.label} → {mapped})",
                macro_label=macro.label,
                micro_label=micro.label,
                macro_confidence=macro.confidence,
                micro_confidence=micro.confidence,
            )

        # Macro wins — use macro label directly
        return ConflictResolutionResult(
            final_label=macro.label,
            strategy="smart_weighted",
            reason="Weighted macro score higher or equal",
            macro_label=macro.label,
            micro_label=micro.label,
            macro_confidence=macro.confidence,
            micro_confidence=micro.confidence,
        )


class LabelOnlyConflictResolver(ConflictResolverContract):
    def resolve(self, macro: ModelPrediction, micro: ModelPrediction) -> ConflictResolutionResult:
        return ConflictResolutionResult(
            final_label=macro.label,
            strategy="label_only",
            reason="Label-only mode not used; falling back to macro",
            macro_label=macro.label,
            micro_label=micro.label,
            macro_confidence=macro.confidence,
            micro_confidence=micro.confidence,
        )
