"use client";

import { useId, useRef, useState } from "react";
import { UploadCloud } from "lucide-react";

interface DropzoneProps {
  label: string;
  helperText: string;
  accept?: string;
  multiple?: boolean;
  disabled?: boolean;
  onFilesSelected: (files: FileList) => void;
  compact?: boolean;
}

export function Dropzone({
  label,
  helperText,
  accept = "image/png,image/jpeg,image/webp",
  multiple = false,
  disabled = false,
  onFilesSelected,
  compact = false,
}: DropzoneProps) {
  const inputId = useId();
  const inputRef = useRef<HTMLInputElement | null>(null);
  const [isDragging, setIsDragging] = useState(false);

  const handleOpenPicker = () => {
    if (!disabled) {
      inputRef.current?.click();
    }
  };

  return (
    <div>
      <input
        ref={inputRef}
        id={inputId}
        type="file"
        accept={accept}
        multiple={multiple}
        disabled={disabled}
        className="sr-only"
        onChange={(e) => {
          if (e.target.files && e.target.files.length > 0) {
            onFilesSelected(e.target.files);
            e.target.value = "";
          }
        }}
      />
      <div
        role="button"
        tabIndex={disabled ? -1 : 0}
        aria-label={label}
        aria-disabled={disabled}
        onClick={handleOpenPicker}
        onKeyDown={(e) => {
          if (e.key === "Enter" || e.key === " ") {
            e.preventDefault();
            handleOpenPicker();
          }
        }}
        onDragOver={(e) => {
          e.preventDefault();
          if (!disabled) setIsDragging(true);
        }}
        onDragLeave={() => setIsDragging(false)}
        onDrop={(e) => {
          e.preventDefault();
          setIsDragging(false);
          if (!disabled && e.dataTransfer.files.length > 0) {
            onFilesSelected(e.dataTransfer.files);
          }
        }}
        className={`group flex cursor-pointer flex-col items-center justify-center rounded-2xl border-2 border-dashed text-center transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-cyan-400 ${
          compact ? "px-4 py-6" : "px-6 py-10"
        } ${
          disabled
            ? "cursor-not-allowed border-slate-800 bg-slate-900/40 opacity-60"
            : isDragging
              ? "border-cyan-400 bg-cyan-500/10"
              : "border-slate-700 bg-slate-950/60 hover:border-cyan-400/70 hover:bg-slate-900/70"
        }`}
      >
        <div
          className={`rounded-full border border-slate-700 bg-slate-900 p-3 text-cyan-300 transition group-hover:border-cyan-400/50 ${
            isDragging ? "scale-105 border-cyan-400" : ""
          }`}
        >
          <UploadCloud className="h-6 w-6" aria-hidden="true" />
        </div>
        <p className="mt-3 text-sm font-medium text-slate-100">{label}</p>
        <p className="mt-1 max-w-md text-xs text-slate-400">{helperText}</p>
        <span className="mt-3 inline-flex items-center rounded-lg border border-slate-700 bg-slate-900 px-3 py-1 text-xs font-medium text-slate-200 group-hover:border-slate-600">
          Browse files or drop here
        </span>
      </div>
    </div>
  );
}
