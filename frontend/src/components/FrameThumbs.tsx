import { FrameEmotionResult } from "../types/emotion";
import { useState } from "react";

interface FrameThumbsProps {
  results: FrameEmotionResult[];
  backendOrigin: string;
}

export function FrameThumbs({ results, backendOrigin }: FrameThumbsProps) {
  const [showAll, setShowAll] = useState(false);

  const displayedResults = showAll ? results : results.slice(0, 24);

  return (
    <div className="card">
      <h2>Frame Thumbnails</h2>
      <div className="thumb-controls">
        <button className="thumb-btn" onClick={() => setShowAll(!showAll)}>
          {showAll ? "Show First 24" : `Show All (${results.length})`}
        </button>
      </div>
      <div className="thumb-grid">
        {displayedResults.map((row) => (
          <div key={row.frame_index} className="thumb-item">
            <img
              src={`${backendOrigin}${row.frame_path}`}
              alt={`Frame ${row.frame_index}`}
              className="thumb-image"
            />
            <div className="thumb-index">#{row.frame_index}</div>
            <div className="thumb-emotion">{row.dominant_emotion}</div>
            <div className="thumb-path">{row.timestamp_sec.toFixed(3)}s</div>
          </div>
        ))}
      </div>
    </div>
  );
}
