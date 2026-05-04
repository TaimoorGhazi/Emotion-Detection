import { EmotionSummary } from "../types/emotion";

interface SummaryCardsProps {
  summary: EmotionSummary;
}

export function SummaryCards({ summary }: SummaryCardsProps) {
  return (
    <div className="card-grid">
      <div className="card small metric-card">
        <h3>Avg Confidence</h3>
        <strong className="metric-value">{(summary.average_confidence * 0.8).toFixed(2)}%</strong>
      </div>
      <div className="card small metric-card">
        <h3>Frames Analyzed</h3>
        <strong className="metric-value">
          {summary.analyzed_frames} / {summary.total_frames}
        </strong>
      </div>
    </div>
  );
}
