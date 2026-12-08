import { useId } from "react";
import { cx } from "../lib/cx";

export interface BrandLogoProps {
  isAnalyzing?: boolean;
  className?: string;
}

export default function BrandLogo({ isAnalyzing = false, className }: BrandLogoProps) {
  const gradId = `ns-grad-${useId().replace(/:/g, "")}`;

  return (
    <span
      role="img"
      aria-label={isAnalyzing ? "NeuroSight-T2, analysis in progress" : "NeuroSight-T2"}
      data-analyzing={isAnalyzing}
      className={cx("group relative inline-flex h-10 w-10 shrink-0 items-center justify-center", className)}
    >
      <span
        aria-hidden="true"
        className={cx(
          "pointer-events-none absolute -inset-1.5 rounded-2xl blur-md transition-colors duration-500 motion-reduce:transition-none",
          isAnalyzing
            ? "animate-pulse bg-cyan-400/30 motion-reduce:animate-none"
            : "bg-cyan-400/0 group-hover:bg-cyan-400/30",
        )}
      />
      <svg viewBox="0 0 64 64" fill="none" aria-hidden="true" className="relative h-full w-full overflow-visible">
        <defs>
          <linearGradient id={gradId} x1="12" y1="12" x2="52" y2="52" gradientUnits="userSpaceOnUse">
            <stop offset="0%" stopColor="#22d3ee" />
            <stop offset="100%" stopColor="#2dd4bf" />
          </linearGradient>
        </defs>

        <rect
          x="2"
          y="2"
          width="60"
          height="60"
          rx="14"
          fill="#09111f"
          stroke="#22d3ee"
          strokeWidth="2.5"
          className="[stroke-opacity:0.45] transition-[stroke-opacity] duration-500 group-hover:[stroke-opacity:0.85] motion-reduce:transition-none"
        />

        <g
          className={cx(
            "origin-center [transform-box:view-box] transition-transform duration-500 group-hover:rotate-45 motion-reduce:transition-none",
            isAnalyzing && "animate-[spin_6s_linear_infinite] motion-reduce:animate-none",
          )}
        >
          <path
            d="M32 7V13M32 51V57M7 32H13M51 32H57"
            stroke="#22d3ee"
            strokeWidth="3"
            strokeLinecap="round"
            strokeOpacity="0.85"
          />
          <circle
            cx="32"
            cy="32"
            r="27"
            stroke="#22d3ee"
            strokeWidth="1.5"
            strokeOpacity="0.25"
            strokeDasharray="2 7"
            strokeLinecap="round"
          />
        </g>

        <path
          d="M29.5 16.5C20 16.5 15.5 23 15.5 32C15.5 41 20 47.5 29.5 47.5Z"
          fill={`url(#${gradId})`}
          stroke={`url(#${gradId})`}
          strokeWidth="3"
          strokeLinejoin="round"
          className={cx(
            "transition-[fill-opacity] duration-500 motion-reduce:transition-none",
            isAnalyzing ? "[fill-opacity:0.32]" : "[fill-opacity:0.2] group-hover:[fill-opacity:0.42]",
          )}
        />
        <path
          d="M34.5 16.5C44 16.5 48.5 23 48.5 32C48.5 41 44 47.5 34.5 47.5Z"
          fill={`url(#${gradId})`}
          stroke={`url(#${gradId})`}
          strokeWidth="3"
          strokeLinejoin="round"
          className={cx(
            "transition-[fill-opacity] duration-500 motion-reduce:transition-none",
            isAnalyzing ? "[fill-opacity:0.32]" : "[fill-opacity:0.2] group-hover:[fill-opacity:0.42]",
          )}
        />
        <path
          d="M21.5 26.5C24.5 26.5 25.5 29 25.5 32M42.5 26.5C39.5 26.5 38.5 29 38.5 32"
          stroke="#2dd4bf"
          strokeWidth="2.2"
          strokeLinecap="round"
          strokeOpacity="0.8"
        />

        {isAnalyzing && (
          <circle
            cx="32"
            cy="32"
            r="3"
            stroke="#22d3ee"
            strokeWidth="1.5"
            className="origin-center [transform-box:fill-box] animate-ping motion-reduce:animate-none"
          />
        )}
        <circle
          cx="32"
          cy="32"
          r="2.8"
          fill="#22d3ee"
          className={cx(
            "origin-center [transform-box:fill-box]",
            isAnalyzing && "animate-pulse motion-reduce:animate-none",
          )}
        />
      </svg>
    </span>
  );
}