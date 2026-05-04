import React from "react";
import { analyzeVideo, analyzeImage } from "./api/client";
import { VideoAnalysisResponse, ImageAnalysisResponse } from "./types/emotion";
import { UploadPanel } from "./components/UploadPanel";
import { SummaryCards } from "./components/SummaryCards";
import { EmotionTimeline } from "./components/EmotionTimeline";
import { FrameResultsTable } from "./components/FrameResultsTable";
import { FrameThumbs } from "./components/FrameThumbs";
import { WebcamPanel } from "./components/WebcamPanel";

type Tab = "dashboard" | "webcam";

export default function App() {
  const [activeTab, setActiveTab] = React.useState<Tab>("dashboard");
  const [loading, setLoading] = React.useState(false);
  const [error, setError] = React.useState<string | null>(null);
  const [videoResult, setVideoResult] = React.useState<VideoAnalysisResponse | null>(null);
  const [imageResult, setImageResult] = React.useState<ImageAnalysisResponse | null>(null);
  const backendOrigin = import.meta.env.VITE_BACKEND_ORIGIN || "http://localhost:8000";

  const onAnalyze = async (file: File) => {
    setLoading(true);
    setError(null);
    setVideoResult(null);
    setImageResult(null);
    try {
      if (file.type.startsWith("image/")) {
        const response = await analyzeImage(file);
        setImageResult(response);
      } else {
        const response = await analyzeVideo(file);
        setVideoResult(response);
      }
    } catch (e: any) {
      setError(e?.response?.data?.detail || "Analysis failed");
    } finally {
      setLoading(false);
    }
  };

  const hasResult = videoResult || imageResult;

  return (
    <main className="page">
      <header className="hero card">
        <div className="hero-badge">FYP • Emotion Detection</div>
        <h1>Emotion Analysis Dashboard</h1>
        <p>Upload a video or image, or use your webcam for real-time analysis.</p>
      </header>

      <nav className="tab-bar">
        <button
          className={`tab-btn ${activeTab === "dashboard" ? "active" : ""}`}
          onClick={() => setActiveTab("dashboard")}
        >
          Video Analysis
        </button>
        <button
          className={`tab-btn ${activeTab === "webcam" ? "active" : ""}`}
          onClick={() => setActiveTab("webcam")}
        >
          Live Webcam
        </button>
      </nav>

      {activeTab === "dashboard" && (<>
      <section className="layout-grid">
        <UploadPanel onAnalyze={onAnalyze} loading={loading} />
            <aside className="card tips-card">
              <h2>Best Input Tips</h2>
              <ul>
                <li>Use 10–30s videos with one frontal face</li>
                <li>Good lighting improves confidence scores</li>
                <li>Keep camera stable for cleaner frame extraction</li>
                <li>Images should show a clear frontal face</li>
              </ul>
            </aside>
          </section>

          {error && <div className="error">{error}</div>}

          {!hasResult && !loading && (
            <section className="card empty-state">
              <h2>Ready to Analyze</h2>
              <p>
                Upload a video or image to view emotion predictions, confidence scores,
                and processed frame thumbnails.
              </p>
            </section>
          )}

          {/* ── Image result ─────────────────────────────────── */}
          {imageResult && (
            <section className="results-stack">
              <section className="card-grid">
                <div className="card small metric-card">
                  <h3>Macro</h3>
                  <strong className="metric-value">{imageResult.macro.label}</strong>
                </div>
                <div className="card small metric-card">
                  <h3>Micro</h3>
                  <strong className="metric-value">{imageResult.micro.label}</strong>
                </div>
                <div className="card small metric-card">
                  <h3>Final Resolved Emotion</h3>
                  <strong className="metric-value">{imageResult.resolution.final_label}</strong>
                  <p>
                    Strategy: {imageResult.resolution.strategy} • {imageResult.resolution.reason}
                  </p>
                </div>
              </section>

              {/* Single processed frame thumbnail */}
              <div className="card">
                <h2>Processed Frame</h2>
                <div style={{ display: "flex", gap: "1rem", alignItems: "flex-start", flexWrap: "wrap" }}>
                  {imageResult.frame.frame_path && (
                    <img
                      src={`${backendOrigin}/${imageResult.frame.frame_path}`}
                      alt="Processed frame"
                      style={{ maxWidth: 320, borderRadius: 8, border: "1px solid #333" }}
                    />
                  )}
                  <div>
                    <p><strong>Dominant Emotion:</strong> {imageResult.frame.dominant_emotion}</p>
                    <p><strong>Confidence:</strong> {imageResult.frame.confidence.toFixed(2)}%</p>
                    <p><strong>Face Detected:</strong> {imageResult.frame.face_detected ? "Yes" : "No"}</p>
                    {Object.keys(imageResult.frame.emotions).length > 0 && (
                      <table className="mini-table">
                        <thead><tr><th>Emotion</th><th>Score</th></tr></thead>
                        <tbody>
                          {Object.entries(imageResult.frame.emotions).map(([k, v]) => (
                            <tr key={k}><td>{k}</td><td>{Number(v).toFixed(2)}%</td></tr>
                          ))}
                        </tbody>
                      </table>
                    )}
                  </div>
                </div>
              </div>
            </section>
          )}

          {/* ── Video result ─────────────────────────────────── */}
          {videoResult && (
            <section className="results-stack">
              <section className="card-grid">
                <div className="card small metric-card">
                  <h3>Macro</h3>
                  <strong className="metric-value">{videoResult.macro.label}</strong>
                </div>
                <div className="card small metric-card">
                  <h3>Micro</h3>
                  <strong className="metric-value">{videoResult.micro.label}</strong>
                </div>
                <div className="card small metric-card">
                  <h3>Final Resolved Emotion</h3>
                  <strong className="metric-value">{videoResult.resolution.final_label}</strong>
                </div>
              </section>

              <SummaryCards summary={videoResult.summary} />
              <EmotionTimeline results={videoResult.results} />
              <FrameResultsTable results={videoResult.results} />
              <FrameThumbs results={videoResult.results} backendOrigin={backendOrigin} />
        </section>
      )}
      </>)}

      {activeTab === "webcam" && <WebcamPanel />}
    </main>
  );
}
