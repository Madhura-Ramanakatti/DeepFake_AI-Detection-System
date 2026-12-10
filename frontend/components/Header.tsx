"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { RefreshCw, ScanSearch, Shield } from "lucide-react";
import type { BackendHealthStatus, InferenceSourceMode } from "../lib/types";
import { MockBadge } from "./MockBadge";

interface HeaderProps {
  inferenceMode: InferenceSourceMode;
  onChangeInferenceMode: (mode: InferenceSourceMode) => void;
  health: BackendHealthStatus;
  onRefreshHealth: () => void;
  onOpenPrivacy: () => void;
}

export function Header({
  inferenceMode,
  onChangeInferenceMode,
  health,
  onRefreshHealth,
  onOpenPrivacy,
}: HeaderProps) {
  const isMock = inferenceMode === "mock";
  const pathname = usePathname();

  const navItems = [
    { href: "/", label: "Home" },
    { href: "/dashboard", label: "Dashboard" },
    { href: "/handwriting", label: "Handwriting" },
    { href: "/signature", label: "Signature" },
  ];

  return (
    <header className="border-b border-slate-800/80 bg-slate-950/80 backdrop-blur-md">
      <div className="mx-auto flex max-w-6xl flex-col gap-3 px-4 py-4 sm:px-6 lg:px-8">
        <div className="flex flex-col gap-4 sm:flex-row sm:items-center sm:justify-between">
        <div className="flex items-start gap-3.5">
          <div className="flex h-11 w-11 shrink-0 items-center justify-center rounded-xl border border-cyan-400/30 bg-gradient-to-br from-cyan-500/20 to-slate-900 text-cyan-300 shadow-lg shadow-cyan-950/40">
            <ScanSearch className="h-6 w-6" aria-hidden="true" />
          </div>
          <div>
            <div className="flex flex-wrap items-center gap-2.5">
              <h1 className="text-xl font-bold tracking-tight text-slate-50 sm:text-2xl">
                DeepFake AI Detection System
              </h1>
              <MockBadge compact isMock={isMock} />
            </div>
            <p className="mt-0.5 text-sm text-slate-300">
              Handwriting Analysis and Signature Comparison
            </p>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          {/* Live FastAPI Status Pill */}
          <div className="inline-flex items-center gap-1.5 rounded-lg border border-slate-800 bg-slate-900/90 px-2.5 py-1.5 text-xs text-slate-300">
            <span
              className={`h-2 w-2 rounded-full ${
                health.status === "ok"
                  ? "bg-emerald-400"
                  : health.status === "degraded"
                    ? "bg-amber-400"
                    : "bg-rose-400"
              }`}
              aria-hidden="true"
            />
            <span>
              API:{" "}
              {health.status === "ok"
                ? "Models Ready"
                : health.status === "degraded"
                  ? "Degraded"
                  : "Offline"}
            </span>
            <button
              type="button"
              onClick={onRefreshHealth}
              aria-label="Refresh backend API status"
              className="ml-1 rounded p-0.5 text-slate-400 transition hover:text-slate-100 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-cyan-400"
            >
              <RefreshCw className="h-3 w-3" aria-hidden="true" />
            </button>
          </div>

          {/* Explicit Inference Mode Toggle */}
          <div
            role="group"
            aria-label="Inference source mode"
            className="inline-flex rounded-lg border border-slate-700 bg-slate-900 p-0.5 text-xs"
          >
            <button
              type="button"
              onClick={() => onChangeInferenceMode("live")}
              aria-pressed={!isMock}
              className={`rounded-md px-2.5 py-1 font-medium transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-cyan-400 ${
                !isMock
                  ? "bg-emerald-500/20 text-emerald-200"
                  : "text-slate-400 hover:text-slate-200"
              }`}
            >
              Live API
            </button>
            <button
              type="button"
              onClick={() => onChangeInferenceMode("mock")}
              aria-pressed={isMock}
              className={`rounded-md px-2.5 py-1 font-medium transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-cyan-400 ${
                isMock
                  ? "bg-amber-500/20 text-amber-200"
                  : "text-slate-400 hover:text-slate-200"
              }`}
            >
              Opt-In Demo
            </button>
          </div>

          <button
            type="button"
            onClick={onOpenPrivacy}
            className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-900 px-3 py-1.5 text-xs font-medium text-slate-100 transition hover:border-cyan-400/60 hover:bg-slate-800 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-cyan-400"
          >
            <Shield className="h-3.5 w-3.5 text-cyan-300" aria-hidden="true" />
            Privacy &amp; Legal Notice
          </button>
        </div>
        </div>

        <nav
          aria-label="Primary navigation"
          className="flex flex-wrap items-center gap-1.5 border-t border-slate-800/70 pt-2.5"
        >
          {navItems.map((item) => {
            const active =
              item.href === "/"
                ? pathname === "/"
                : pathname.startsWith(item.href);
            return (
              <Link
                key={item.href}
                href={item.href}
                className={`rounded-lg px-3 py-1.5 text-xs font-medium transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-cyan-400 ${
                  active
                    ? "border border-cyan-400/40 bg-cyan-500/15 text-cyan-200"
                    : "border border-transparent text-slate-300 hover:bg-slate-900 hover:text-slate-50"
                }`}
              >
                {item.label}
              </Link>
            );
          })}
        </nav>
      </div>
    </header>
  );
}
