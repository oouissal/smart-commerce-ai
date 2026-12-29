/** Image picker for visual search: validates type/size before upload. */

import { useRef, useState, type ChangeEvent } from "react";

interface ImageUploaderProps {
  onFile: (file: File) => void;
  disabled?: boolean;
}

const MAX_BYTES = 5 * 1024 * 1024;
const ACCEPTED = ["image/png", "image/jpeg", "image/webp"];

export function ImageUploader({ onFile, disabled = false }: ImageUploaderProps) {
  const inputRef = useRef<HTMLInputElement>(null);
  const [preview, setPreview] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [fileName, setFileName] = useState<string | null>(null);

  function handleChange(event: ChangeEvent<HTMLInputElement>) {
    setError(null);
    setPreview(null);
    setFileName(null);

    const file = event.target.files?.[0];
    if (!file) return;
    if (!ACCEPTED.includes(file.type)) {
      setError("Only PNG, JPEG or WebP images are allowed.");
      return;
    }
    if (file.size > MAX_BYTES) {
      setError("Image must be smaller than 5 MB.");
      return;
    }
    setFileName(file.name);
    setPreview(URL.createObjectURL(file));
    onFile(file);
  }

  return (
    <div className="image-uploader" data-testid="image-uploader">
      <input
        ref={inputRef}
        type="file"
        accept={ACCEPTED.join(",")}
        onChange={handleChange}
        disabled={disabled}
        aria-label="Upload image for visual search"
        data-testid="image-input"
      />
      {fileName && (
        <p className="file-name" data-testid="file-name">
          {fileName}
        </p>
      )}
      {preview && <img src={preview} alt="Upload preview" className="preview" />}
      {error && (
        <p role="alert" data-testid="upload-error">
          {error}
        </p>
      )}
    </div>
  );
}
