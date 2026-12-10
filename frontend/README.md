# Frontend Prototype

Next.js (App Router) + React + TypeScript + Tailwind CSS + Framer Motion interface for **DeepFake AI Detection System: Handwriting Analysis and Signature Comparison**.

> **Important:** Until the FastAPI + PyTorch backend is connected, all analysis outputs are **MOCK / DEMO** placeholders.

## Features Implemented
- **Analyze Handwriting** (`components/HandwritingWorkspace.tsx`): Drag-and-drop upload, preview, client-side `<canvas>` quality checks (`lib/imageQuality.ts`) for blur, glare, low resolution, and poor crop, plus loading/error/MOCK result states.
- **Compare Signature** (`components/SignatureWorkspace.tsx`): Separate genuine reference signature (1–5) and query signature (1) upload zones, displaying **Likely Genuine**, **Possible Forgery**, or **Inconclusive** MOCK outcomes with uncertainty bands and explicit non-legal-authentication disclaimers.
- **Privacy by Default** (`components/PrivacyPanel.tsx`): Browser-memory-only previews (`URL.createObjectURL` revoked on clear/unmount), zero `localStorage` or external upload persistence.

## Run Locally (from project root)
```bash
npm install
npm run dev
```
