import path from "node:path";
import type { NextConfig } from "next";

const isGitHubPages = process.env.GITHUB_PAGES === "true";

const nextConfig: NextConfig = {
  reactStrictMode: true,
  outputFileTracingRoot: path.resolve(__dirname, ".."),
  ...(isGitHubPages
    ? {
        output: "export",
        trailingSlash: true,
        basePath: "/DeepFake_AI-Detection-System",
        images: { unoptimized: true },
      }
    : {}),
};

export default nextConfig;
