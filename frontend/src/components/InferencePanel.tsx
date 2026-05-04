import React from "react";
import { microPredict } from "../api/client";
import { MicroPredictResponse } from "../types/emotion";

export function InferencePanel() {
  const [file, setFile] = React.useState<File | null>(null);
  const [preview, setPreview] = React.useState<string | null>(null);
  const [loading, setLoading] = React.useState(false);
  const [error, setError] = React.useState<string | null>(null);
  const [result, setResult] = React.useState<MicroPredictResponse | null>(null);

  const handleFileChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    const selected = e.target.files?.[0] ?? null;
    setFile(selected);
    setResult(null);
    setError(null);
    if (selected) {
      const url = URL.createObjectURL(selected);
      setPreview(url);
    } else {
      setPreview(null);
    }
  };

  const handlePredict = async () => {
    if (!file) return;
    setLoading(true);
    setError(null);
    setResult(null);
    try {
      const res = await microPredict(file);
      setResult(res);
    } catch (e: any) {
      setError(e?.response?.data?.detail || "Prediction failed");
    } finally {
      setLoading(false);
    }
  };

  const sortedScores = result
    ? Object.entries(result.scores).sort(([, a], [, b]) => b - a)
    : [];

  return (
    <div className="inference-container">
      {/* Upload area */}
      <div className="card upload-card">
        <h2>Micro-Expression Inference</h2>
        <p>Upload a single image to get a micro-expression prediction from the Student ResNet18 model.</p>
        <label className="file-input-wrap">
          <input type="file" accept="image/*" onChange={handleFileChange} />
        </label>
        {file && <div className="selected-file">Selected: {file.name}</div>}
        <button
          disabled={!file || loading}
          onClick={handlePredict}
          className="primary-btn analyze-btn"
        >
          {loading ? "Predicting..." : "🔍 Run Inference"}
        </button>
      </div>

      {error && <div className="error">{error}</div>}

      {/* Results */}
      {(preview || result) && (
        <div className="inference-results">
          {/* Image preview */}
          {preview && (
            <div className="card inference-preview-card">
              <h2>Image Preview</h2>
              <img src={preview} alt="Uploaded preview" className="inference-preview-img" />
            </div>
          )}

          {/* Prediction result */}
          {result && (
            <>
              <div className="card-grid inference-metric-grid">
                <div className="card small metric-card inference-highlight">
                  <h3>Prediction</h3>
                  <strong className="metric-value">{result.prediction}</strong>
                </div>
                <div className="card small metric-card">
                  <h3>Confidence</h3>
                  <strong className="metric-value">{result.confidence.toFixed(2)}%</strong>
                </div>
                <div className="card small metric-card">
                  <h3>Provider</h3>
                  <strong className="metric-value provider-label">{result.provider}</strong>
                </div>
              </div>

              <div className="card">
                <h2>Class Scores</h2>
                <div className="score-bars">
                  {sortedScores.map(([label, score]) => (
                    <div key={label} className="score-row">
                      <span className="score-label">{label}</span>
                      <div className="score-track">
                        <div
                          className={`score-fill ${label === result.prediction ? "score-fill-active" : ""}`}
                          style={{ width: `${(score * 100).toFixed(1)}%` }}
                        />
                      </div>
                      <span className="score-value">{(score * 100).toFixed(2)}%</span>
                    </div>
                  ))}
                </div>
              </div>
            </>
          )}
        </div>
      )}

      {!result && !loading && !error && (
        <div className="card empty-state">
          <h2>Ready to Predict</h2>
          <p>Upload a face image above. The model will predict micro-expressions: negative, positive, or surprise.</p>
        </div>
      )}
    </div>
  );
}
