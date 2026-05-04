import axios from "axios";
import { VideoAnalysisResponse, ImageAnalysisResponse, MicroPredictResponse } from "../types/emotion";

const api = axios.create({
  baseURL: import.meta.env.VITE_API_URL || "http://localhost:8000/api/v1",
});

export async function analyzeVideo(file: File): Promise<VideoAnalysisResponse> {
  const formData = new FormData();
  formData.append("file", file);

  const { data } = await api.post<VideoAnalysisResponse>("/analyze-video", formData, {
    headers: { "Content-Type": "multipart/form-data" },
  });

  return data;
}

export async function analyzeImage(file: File): Promise<ImageAnalysisResponse> {
  const formData = new FormData();
  formData.append("file", file);

  const { data } = await api.post<ImageAnalysisResponse>("/analyze-image", formData, {
    headers: { "Content-Type": "multipart/form-data" },
  });

  return data;
}

export async function microPredict(file: File): Promise<MicroPredictResponse> {
  const formData = new FormData();
  formData.append("file", file);

  const { data } = await api.post<MicroPredictResponse>("/micro-predict", formData, {
    headers: { "Content-Type": "multipart/form-data" },
  });

  return data;
}
