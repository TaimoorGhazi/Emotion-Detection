from app.core.settings import settings
from app.services.contracts import MacroAnalyzerContract, MicroAnalyzerContract, ConflictResolverContract
from app.services.micro_analyzer import (
    StudentResnetMicroAnalyzer,
    StudentMobileNetV3MicroAnalyzer,
    NullMicroAnalyzer,
    MerCnnMicroAnalyzer,
    HstaMicroAnalyzer,
    VitMicroAnalyzer,
    Resnet50SentimentMicroAnalyzer,
    MicronBertMicroAnalyzer,
)
from app.services.conflict_resolver import (
    ConfidenceConflictResolver,
    WeightedConflictResolver,
    MicroOnlyConflictResolver,
    SmartWeightedConflictResolver,
    LabelOnlyConflictResolver,
)


def build_macro_analyzer() -> MacroAnalyzerContract:
    if settings.macro_provider in {"none", "disabled"}:
        from app.services.emotion_analyzer import NullMacroAnalyzer

        return NullMacroAnalyzer(reason="Macro analyzer disabled by config")

    from app.services.emotion_analyzer import DeepFaceMacroAnalyzer

    return DeepFaceMacroAnalyzer(
        detector_backend=settings.detector_backend,
        enforce_detection=settings.enforce_detection,
    )


def build_micro_analyzer() -> MicroAnalyzerContract:
    if not settings.micro_enabled:
        return NullMicroAnalyzer(reason="Micro analyzer disabled by config")

    labels = list(settings.micro_labels)

    if settings.micro_provider in ("student_resnet18", "new_student_resnet18"):
        return StudentResnetMicroAnalyzer(
            model_path=settings.micro_model_path,
            labels=labels,
            expected_sha256=settings.micro_checkpoint_sha256,
            allow_unsafe_pickle=settings.micro_allow_unsafe_pickle,
            input_size=settings.micro_input_size,
            mean=settings.micro_norm_mean,
            std=settings.micro_norm_std,
            max_frames=settings.micro_max_frames,
            provider_name=settings.micro_provider,
        )

    if settings.micro_provider == "student_mobilenetv3":
        return StudentMobileNetV3MicroAnalyzer(
            model_path=settings.micro_model_path,
            labels=labels,
            expected_sha256=settings.micro_checkpoint_sha256,
            allow_unsafe_pickle=settings.micro_allow_unsafe_pickle,
            input_size=settings.micro_input_size,
            mean=settings.micro_norm_mean,
            std=settings.micro_norm_std,
            max_frames=settings.micro_max_frames,
            provider_name=settings.micro_provider,
        )

    if settings.micro_provider == "mercnn":
        return MerCnnMicroAnalyzer(
            model_path=settings.micro_model_path,
            labels=labels,
            expected_sha256=settings.micro_checkpoint_sha256,
            allow_unsafe_pickle=settings.micro_allow_unsafe_pickle,
            input_size=settings.micro_input_size,
            max_frames=settings.micro_max_frames,
        )

    if settings.micro_provider == "hsta":
        return HstaMicroAnalyzer(
            model_path=settings.micro_model_path,
            labels=labels,
            repo_path=settings.micro_hsta_repo_path,
            expected_sha256=settings.micro_checkpoint_sha256,
            allow_unsafe_pickle=settings.micro_allow_unsafe_pickle,
            model_name=settings.micro_hsta_model_name,
            input_size=settings.micro_input_size,
            num_frames=settings.micro_hsta_num_frames,
            model_header_mode=settings.micro_hsta_header_mode,
            max_frames=settings.micro_max_frames,
        )

    if settings.micro_provider == "vit":
        return VitMicroAnalyzer(
            model_path=settings.micro_model_path,
            labels=labels,
            expected_sha256=settings.micro_checkpoint_sha256,
            allow_unsafe_pickle=settings.micro_allow_unsafe_pickle,
            vit_model_name=settings.micro_vit_model_name,
            input_size=settings.micro_input_size,
            mean=settings.micro_norm_mean,
            std=settings.micro_norm_std,
            max_frames=settings.micro_max_frames,
        )

    if settings.micro_provider == "resnet50_sentiment":
        return Resnet50SentimentMicroAnalyzer(
            model_path=settings.micro_model_path,
            labels=labels,
            expected_sha256=settings.micro_checkpoint_sha256,
            allow_unsafe_pickle=settings.micro_allow_unsafe_pickle,
            input_size=settings.micro_input_size,
            mean=settings.micro_norm_mean,
            std=settings.micro_norm_std,
            max_frames=settings.micro_max_frames,
        )

    if settings.micro_provider == "micron_bert":
        return MicronBertMicroAnalyzer(
            model_path=settings.micro_model_path,
            labels=labels,
            expected_sha256=settings.micro_checkpoint_sha256,
            allow_unsafe_pickle=settings.micro_allow_unsafe_pickle,
            input_size=settings.micro_input_size,
            mean=settings.micro_norm_mean,
            std=settings.micro_norm_std,
            max_frames=settings.micro_max_frames,
        )

    return NullMicroAnalyzer(reason=f"Unknown micro provider: {settings.micro_provider}")


def build_conflict_resolver() -> ConflictResolverContract:
    if settings.conflict_strategy == "micro_only":
        return MicroOnlyConflictResolver()

    if settings.conflict_strategy == "label_only":
        return LabelOnlyConflictResolver()

    if settings.conflict_strategy == "smart_weighted":
        return SmartWeightedConflictResolver(
            macro_weight=settings.macro_weight,
            micro_weight=settings.micro_weight,
        )

    if settings.conflict_strategy == "weighted":
        return WeightedConflictResolver(
            macro_weight=settings.macro_weight,
            micro_weight=settings.micro_weight,
        )
    return ConfidenceConflictResolver()
