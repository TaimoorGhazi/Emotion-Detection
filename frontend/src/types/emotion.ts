export interface FrameEmotionResult {
  frame_index: number;
  timestamp_sec: number;
  dominant_emotion: string;
  confidence: number;
  emotions: Record<string, number>;
  face_detected: boolean;
  frame_path: string;
  macro_emotion: string;
  micro_emotion: string;
}

export interface EmotionSummary {
  dominant_emotion: string;
  emotion_distribution: Record<string, number>;
  average_confidence: number;
  total_frames: number;
  analyzed_frames: number;
}

export interface ModelPrediction {
  label: string;
  confidence: number;
  scores: Record<string, number>;
  status: string;
  provider: string;
  message?: string | null;
}

export interface ConflictResolution {
  final_label: string;
  strategy: string;
  reason: string;
  macro_label: string;
  micro_label: string;
  macro_confidence: number;
  micro_confidence: number;
}

export interface VideoAnalysisResponse {
  video_name: string;
  fps_used: number;
  results: FrameEmotionResult[];
  summary: EmotionSummary;
  macro: ModelPrediction;
  micro: ModelPrediction;
  resolution: ConflictResolution;
  metadata: Record<string, number | string>;
}

export interface ImageAnalysisResponse {
  image_name: string;
  frame: FrameEmotionResult;
  macro: ModelPrediction;
  micro: ModelPrediction;
  resolution: ConflictResolution;
  metadata: Record<string, number | string>;
}

export interface MicroPredictResponse {
  image_name: string;
  prediction: string;
  confidence: number;
  scores: Record<string, number>;
  provider: string;
}
