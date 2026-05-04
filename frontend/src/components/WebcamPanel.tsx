import React, { useRef, useCallback, useEffect, useState } from "react";
import {
  LineChart,
  Line,
  XAxis,
  YAxis,
  Tooltip,
  ResponsiveContainer,
  CartesianGrid,
} from "recharts";

/* ── Types ─────────────────────────────────────────────────────── */
interface EmotionResult {
  macro: { label: string; confidence: number; emotions: Record<string, number>; provider?: string };
  micro: { label: string; confidence: number; scores: Record<string, number>; provider?: string };
  final: { label: string; strategy: string; reason: string };
  smoothed_emotions: Record<string, number>;
  face_box: { x: number; y: number; w: number; h: number } | null;
  latency_ms: number;
}

interface HistoryEntry {
  time: number;
  result: EmotionResult;
}

const EMOTION_COLORS: Record<string, string> = {
  angry: "#ef4444",
  disgust: "#a855f7",
  fear: "#f59e0b",
  happy: "#22c55e",
  sad: "#3b82f6",
  surprise: "#ec4899",
  neutral: "#94a3b8",
  sadness: "#3b82f6",
  negative: "#ef4444",
  positive: "#22c55e",
};

/* ── Component ─────────────────────────────────────────────────── */
export function WebcamPanel() {
  const videoRef = useRef<HTMLVideoElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const wsRef = useRef<WebSocket | null>(null);
  const intervalRef = useRef<number | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const startTimeRef = useRef<number>(0);
  const sentQueueRef = useRef<number[]>([]);

  const [active, setActive] = useState(false);
  const [status, setStatus] = useState<"idle" | "connecting" | "running" | "error">("idle");
  const [lastResult, setLastResult] = useState<EmotionResult | null>(null);
  const [fps, setFps] = useState(3);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [history, setHistory] = useState<HistoryEntry[]>([]);
  const [delayMs, setDelayMs] = useState<number | null>(null);

  const backendOrigin = import.meta.env.VITE_BACKEND_ORIGIN || "http://localhost:8000";
  const wsUrl = backendOrigin.replace(/^http/, "ws") + "/api/v1/ws/webcam";

  /* ── Start / Stop ─────────────────────────────────────────── */
  const start = useCallback(async () => {
    setErrorMsg(null);
    setStatus("connecting");
    setLastResult(null);
    setHistory([]);
    startTimeRef.current = Date.now();

    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { width: 640, height: 480, facingMode: "user" },
        audio: false,
      });
      streamRef.current = stream;
      if (videoRef.current) {
        videoRef.current.srcObject = stream;
        await videoRef.current.play();
      }

      const ws = new WebSocket(wsUrl);
      wsRef.current = ws;

      ws.onopen = () => {
        setStatus("running");
        setActive(true);
        intervalRef.current = window.setInterval(() => {
          sendFrame();
        }, 1000 / fps);
      };

      ws.onmessage = (ev) => {
        try {
          const data: EmotionResult = JSON.parse(ev.data);
          if ((data as any).error) return;
          setLastResult(data);
          drawOverlay(data);
          const sentAt = sentQueueRef.current.shift();
          if (sentAt) {
            setDelayMs(Date.now() - sentAt);
          }
          const elapsed = (Date.now() - startTimeRef.current) / 1000;
          const entry: HistoryEntry = { time: elapsed, result: data };
          setHistory((prev) => [...prev, entry]);
        } catch {
          /* ignore malformed */
        }
      };

      ws.onerror = () => {
        setErrorMsg("WebSocket connection error — is the backend running?");
        setStatus("error");
      };

      ws.onclose = () => {
        setActive(false);
        setStatus("idle");
      };
    } catch (err: any) {
      setErrorMsg(err?.message || "Could not access webcam");
      setStatus("error");
    }
  }, [wsUrl, fps]);

  const stop = useCallback(() => {
    if (intervalRef.current) {
      clearInterval(intervalRef.current);
      intervalRef.current = null;
    }
    wsRef.current?.close();
    wsRef.current = null;
    streamRef.current?.getTracks().forEach((t) => t.stop());
    streamRef.current = null;
    if (videoRef.current) videoRef.current.srcObject = null;
    setActive(false);
    setStatus("idle");

    const ctx = canvasRef.current?.getContext("2d");
    if (ctx && canvasRef.current) {
      ctx.clearRect(0, 0, canvasRef.current.width, canvasRef.current.height);
    }
  }, []);

  useEffect(() => {
    return () => { stop(); };
  }, [stop]);

  /* ── Capture a frame and send via WS ─────────────────────── */
  const sendFrame = useCallback(() => {
    const video = videoRef.current;
    const ws = wsRef.current;
    if (!video || !ws || ws.readyState !== WebSocket.OPEN) return;

    const offscreen = document.createElement("canvas");
    offscreen.width = video.videoWidth || 640;
    offscreen.height = video.videoHeight || 480;
    const ctx = offscreen.getContext("2d");
    if (!ctx) return;
    ctx.drawImage(video, 0, 0, offscreen.width, offscreen.height);

    const dataUrl = offscreen.toDataURL("image/jpeg", 0.7);
    sentQueueRef.current.push(Date.now());
    ws.send(dataUrl);
  }, []);

  /* ── Draw bounding box + emotion bars on canvas overlay ──── */
  const drawOverlay = useCallback((result: EmotionResult) => {
    const canvas = canvasRef.current;
    const video = videoRef.current;
    if (!canvas || !video) return;

    const vw = video.videoWidth || 640;
    const vh = video.videoHeight || 480;
    canvas.width = vw;
    canvas.height = vh;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    ctx.clearRect(0, 0, vw, vh);

    if (result.face_box) {
      const { x, y, w, h } = result.face_box;
      // ── Face bounding box ────────────────────────────
      const finalColor = EMOTION_COLORS[result.final.label.toLowerCase()] || "#22c55e";
      ctx.strokeStyle = finalColor;
      ctx.lineWidth = 3;
      ctx.strokeRect(x, y, w, h);

      // ── Macro / Micro dominant labels ───────────────
      const macroText = `Macro: ${result.macro.label}`;
      const microText = `Micro: ${result.micro.label}`;
      ctx.font = "bold 13px Inter, system-ui, sans-serif";
      const badgeW = Math.max(ctx.measureText(macroText).width, ctx.measureText(microText).width) + 16;
      const badgeH = 42;
      const badgeX = x;
      const badgeY = Math.max(y - badgeH - 6, 6);

      ctx.fillStyle = "rgba(0,0,0,0.7)";
      roundRect(ctx, badgeX, badgeY, badgeW, badgeH, 6);
      ctx.fill();

      ctx.fillStyle = "#fff";
      ctx.fillText(macroText, badgeX + 8, badgeY + 16);
      ctx.fillText(microText, badgeX + 8, badgeY + 34);
    } else {
      // No face detected indicator
      ctx.fillStyle = "rgba(239, 68, 68, 0.8)";
      roundRect(ctx, 10, 10, 170, 28, 6);
      ctx.fill();
      ctx.fillStyle = "#fff";
      ctx.font = "bold 13px Inter, system-ui, sans-serif";
      ctx.fillText("No face detected", 20, 28);
    }

  }, []);

  const dominantSession = React.useMemo(() => {
    if (history.length === 0) return null;
    const counts: Record<string, number> = {};
    for (const entry of history) {
      const lbl = entry.result.final.label || "unknown";
      counts[lbl] = (counts[lbl] || 0) + 1;
    }
    let best = "";
    let bestCount = 0;
    for (const [emotion, count] of Object.entries(counts)) {
      if (count > bestCount) { best = emotion; bestCount = count; }
    }
    return { emotion: best, count: bestCount, pct: Math.round((bestCount / history.length) * 100) };
  }, [history]);

  const weightedEmotions = lastResult?.smoothed_emotions || {};

  const emotionKeys = React.useMemo(() => {
    const keys = new Set<string>();
    for (const entry of history) {
      for (const key of Object.keys(entry.result.smoothed_emotions || {})) {
        keys.add(key);
      }
    }
    if (keys.size === 0 && lastResult) {
      for (const key of Object.keys(lastResult.smoothed_emotions || {})) {
        keys.add(key);
      }
    }
    return Array.from(keys);
  }, [history, lastResult]);

  const timelineData = React.useMemo(() => {
    return history.map((entry) => {
      const weighted = entry.result.smoothed_emotions || {};
      const row: Record<string, number> = {
        time: Number(entry.time.toFixed(1)),
      };
      for (const key of emotionKeys) {
        row[key] = Number(weighted[key] ?? 0);
      }
      return row;
    });
  }, [history, emotionKeys]);

  /* ── UI ───────────────────────────────────────────────────── */
  return (
    <div className="webcam-panel">
      {/* ── Row 1: Video + Real-time Results ──────────── */}
      <div className="webcam-main-row">
        {/* Left: Video feed with overlays */}
        <div className="webcam-video-container card">
          <h2>Live Webcam Feed</h2>
          <div className="webcam-video-wrapper">
            <video ref={videoRef} autoPlay playsInline muted className="webcam-video" />
            <canvas ref={canvasRef} className="webcam-overlay-canvas" />
            {status === "idle" && !lastResult && (
              <div className="webcam-placeholder">
                <span className="webcam-icon">📷</span>
                <p>Click <strong>Start Webcam</strong> to begin real-time emotion analysis</p>
              </div>
            )}
          </div>

          <div className="webcam-controls">
            <label className="webcam-fps-label">
              Capture FPS:
              <select
                value={fps}
                onChange={(e) => setFps(Number(e.target.value))}
                disabled={active}
                className="webcam-fps-select"
              >
                <option value={1}>1 fps</option>
                <option value={2}>2 fps</option>
                <option value={3}>3 fps</option>
                <option value={5}>5 fps</option>
              </select>
            </label>

            {!active ? (
              <button className="btn webcam-start-btn" onClick={start} disabled={status === "connecting"}>
                {status === "connecting" ? "Connecting…" : "▶  Start Webcam"}
              </button>
            ) : (
              <button className="btn webcam-stop-btn" onClick={stop}>
                ■  Stop
              </button>
            )}
          </div>

          {errorMsg && <div className="error">{errorMsg}</div>}
        </div>

        {/* Right: Macro + Micro probabilities only */}
        <div className="webcam-results-col">
          {delayMs !== null && (
            <div className="card metric-card">
              <h3>End-to-End Delay</h3>
              <strong className="metric-value">{Math.round(delayMs)} ms</strong>
              <p>Capture → model → UI</p>
            </div>
          )}
          <div className="card metric-card webcam-final-card">
            <h3>Resolved Emotion</h3>
            <strong
              className="metric-value"
              style={{ color: EMOTION_COLORS[lastResult?.final.label.toLowerCase() ?? ""] || undefined }}
            >
              {lastResult?.final.label ?? "—"}
            </strong>
          </div>

          <div className="webcam-model-row">
            <div className="card metric-card">
              <h3>Macro</h3>
              <strong className="metric-value">
                {lastResult?.macro.label ?? "—"}
              </strong>
            </div>
            <div className="card metric-card">
              <h3>Micro</h3>
              <strong className="metric-value">
                {lastResult?.micro.label ?? "—"}
              </strong>
            </div>
          </div>

          <div className="card webcam-bars-card">
            <h3>Weighted Probabilities</h3>
            <div className="webcam-bars">
              {Object.keys(weightedEmotions).length > 0 ? (
                Object.entries(weightedEmotions)
                  .sort((a, b) => b[1] - a[1])
                  .map(([label, value]) => (
                    <div key={label} className="webcam-bar-row">
                      <span className="webcam-bar-label">{label}</span>
                      <div className="webcam-bar-track">
                        <div
                          className="webcam-bar-fill"
                          style={{
                            width: `${Math.min(value, 100)}%`,
                            background: EMOTION_COLORS[label.toLowerCase()] || "#64748b",
                          }}
                        />
                      </div>
                      <span className="webcam-bar-value">{Number(value).toFixed(1)}%</span>
                    </div>
                  ))
              ) : (
                <p style={{ margin: 0, color: "#64748b" }}>
                  No weighted scores yet (no face or model still warming up).
                </p>
              )}
            </div>
          </div>
        </div>
      </div>

      {dominantSession && (
        <div className="card metric-card webcam-session-stat">
          <h3>Session Dominant</h3>
          <strong
            className="metric-value"
            style={{ color: EMOTION_COLORS[dominantSession.emotion.toLowerCase()] || undefined }}
          >
            {dominantSession.emotion}
          </strong>
          <p>{dominantSession.pct}% of frames</p>
        </div>
      )}

      {history.length > 0 && (
        <div className="card webcam-log-card">
          <h2>Analysis Log</h2>
          <div className="webcam-log-scroll">
            <table className="webcam-log-table">
              <thead>
                <tr>
                  <th>Time</th>
                  <th>Final Emotion</th>
                  <th>Macro</th>
                  <th>Micro</th>
                  <th>Latency</th>
                </tr>
              </thead>
              <tbody>
                {[...history].reverse().slice(0, 50).map((h, i) => (
                  <tr key={i}>
                    <td>{h.time.toFixed(1)}s</td>
                    <td>
                      <span
                        className="webcam-log-badge"
                        style={{ background: EMOTION_COLORS[h.result.final.label.toLowerCase()] || "#64748b" }}
                      >
                        {h.result.final.label}
                      </span>
                    </td>
                    <td>{h.result.macro.label}</td>
                    <td>{h.result.micro.label}</td>
                    <td>{h.result.latency_ms}ms</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {history.length >= 2 && emotionKeys.length > 0 && (
        <div className="card webcam-timeline-card">
          <h2>Emotion Timeline</h2>
          <div className="chart-wrap">
            <ResponsiveContainer>
              <LineChart data={timelineData}>
                <CartesianGrid strokeDasharray="3 3" />
                <XAxis dataKey="time" name="Time (s)" />
                <YAxis domain={[0, 100]} />
                <Tooltip />
                {emotionKeys.map((emotion) => (
                  <Line
                    key={emotion}
                    type="linear"
                    dataKey={emotion}
                    stroke={EMOTION_COLORS[emotion.toLowerCase()] || "#64748b"}
                    strokeWidth={2}
                    dot={false}
                  />
                ))}
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>
      )}
    </div>
  );
}

/* ── Canvas rounded-rect helper (cross-browser) ─────────────── */
function roundRect(
  ctx: CanvasRenderingContext2D,
  x: number, y: number, w: number, h: number, r: number,
) {
  ctx.beginPath();
  ctx.moveTo(x + r, y);
  ctx.lineTo(x + w - r, y);
  ctx.quadraticCurveTo(x + w, y, x + w, y + r);
  ctx.lineTo(x + w, y + h - r);
  ctx.quadraticCurveTo(x + w, y + h, x + w - r, y + h);
  ctx.lineTo(x + r, y + h);
  ctx.quadraticCurveTo(x, y + h, x, y + h - r);
  ctx.lineTo(x, y + r);
  ctx.quadraticCurveTo(x, y, x + r, y);
  ctx.closePath();
}
