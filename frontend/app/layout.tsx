import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "DeepFake AI Detection System — Handwriting Analysis and Signature Comparison",
  description:
    "Research prototype interface for Handwriting Analysis and Signature Comparison. Currently displays MOCK/DEMO outputs only.",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en">
      <body className="min-h-screen bg-obsidian font-sans text-slate-50 antialiased">
        {children}
      </body>
    </html>
  );
}
