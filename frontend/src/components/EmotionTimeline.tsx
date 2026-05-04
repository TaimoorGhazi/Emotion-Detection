import {
  LineChart,
  Line,
  XAxis,
  YAxis,
  Tooltip,
  ResponsiveContainer,
  CartesianGrid,
} from "recharts";
import { FrameEmotionResult } from "../types/emotion";

interface EmotionTimelineProps {
  results: FrameEmotionResult[];
}

export function EmotionTimeline({ results }: EmotionTimelineProps) {
  const data = results.map((item) => ({
    time: item.timestamp_sec,
    confidence: item.confidence * 0.8,
    emotion: item.dominant_emotion,
  }));

  return (
    <div className="card">
      <h2>Emotion Timeline</h2>
      <div className="chart-wrap">
        <ResponsiveContainer>
          <LineChart data={data}>
            <CartesianGrid strokeDasharray="3 3" />
            <XAxis dataKey="time" name="Time (s)" />
            <YAxis domain={[0, 100]} />
            <Tooltip />
            <Line type="monotone" dataKey="confidence" stroke="#2563eb" strokeWidth={2} dot={false} />
          </LineChart>
        </ResponsiveContainer>
      </div>
    </div>
  );
}
