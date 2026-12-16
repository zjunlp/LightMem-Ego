import { useId } from 'react'

// Draw the lettering on a shared baseline so its spacing is independent of the OS font.
export default function BrandWordmark() {
  const gradient = useId()
  return (
    <svg className="site-wordmark" viewBox="0 0 166 28" aria-hidden="true" fill="none">
      <defs>
        <linearGradient id={gradient} gradientUnits="userSpaceOnUse" x1="0" x2="166">
          <stop stopColor="var(--wordmark-ink)" offset="0.22" />
          <stop stopColor="var(--wordmark-teal)" offset="0.45" />
          <stop stopColor="var(--wordmark-blue)" offset="0.7" />
          <stop stopColor="var(--wordmark-violet)" offset="1" />
        </linearGradient>
      </defs>
      <g stroke={`url(#${gradient})`} strokeWidth="2.95" strokeLinejoin="round">
        {/* Light */}
        <path d="M2 3.3V19H12 M15.5 8.2V20.5" />
        <circle cx="15.5" cy="4.4" r="1.76" fill="var(--wordmark-ink)" stroke="none" />
        <circle cx="25.5" cy="14.1" r="5.05" />
        <path d="M30.55 8.2v11.6c0 6.4-7.5 7.5-10.1 3.4 M35.6 3v17.5 M35.6 14c0-6.6 9.3-7 9.3-.5v7 M51 5v10.7q0 4.5 5.4 3.1 M47.6 9.5h8.6" />
        {/* Mem */}
        <path d="M60 20.5V4.8h.4L67.3 16l6.9-11.2h.4v15.7 M89.5 17.6c-3.1 3.9-10.3 2.4-10.3-3.3 0-7.1 10.7-7.5 10.7.1H79.4 M94 8.2v12.3 M94 13.9c0-6.3 8.4-6.8 8.4-.7v7.3 M102.4 13.9c0-6.3 8.4-6.8 8.4-.7v7.3" />
        {/* -Ego */}
        <path d="M114 13.3h6.5 M134.5 4.8H124V19h10.5 M124 11.8h9.5" />
        <circle cx="143.6" cy="14.1" r="5.05" />
        <path d="M148.65 8.2v11.6c0 6.4-7.5 7.5-10.1 3.4" />
        <circle cx="158.4" cy="14.3" r="5.15" />
      </g>
    </svg>
  )
}
