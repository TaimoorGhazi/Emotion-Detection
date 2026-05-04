import React from "react";

interface UploadPanelProps {
  onAnalyze: (file: File) => void;
  loading: boolean;
}

function isImageFile(file: File): boolean {
  return file.type.startsWith("image/");
}

export function UploadPanel({ onAnalyze, loading }: UploadPanelProps) {
  const [file, setFile] = React.useState<File | null>(null);

  const fileKind = file ? (isImageFile(file) ? "Image" : "Video") : null;

  return (
    <div className="card upload-card">
      <h2>Upload Video or Image</h2>
      <p>Select a video or image to preprocess and run emotion analysis.</p>
      <label className="file-input-wrap">
        <input
          type="file"
          accept="video/*,image/*"
          onChange={(e) => setFile(e.target.files?.[0] ?? null)}
        />
      </label>
      {file && <div className="selected-file">Selected ({fileKind}): {file.name}</div>}
      <button
        disabled={!file || loading}
        onClick={() => file && onAnalyze(file)}
        className="primary-btn analyze-btn"
      >
        {loading ? "Analyzing..." : `Analyze ${fileKind ?? "File"}`}
      </button>
    </div>
  );
}
