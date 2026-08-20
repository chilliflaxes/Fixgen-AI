/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{js,jsx}"],
  theme: {
    extend: {
      colors: {
        ink: { DEFAULT: "#101828", soft: "#1E293B", muted: "#5A6472" },
        paper: { DEFAULT: "#F5F6F7", raised: "#FFFFFF", sunk: "#ECEEF1" },
        signal: { DEFAULT: "#C77A0A", soft: "#FDF3E3" },
        verdict: { pass: "#1B7F5A", fail: "#B4362E", passSoft: "#E7F3ED", failSoft: "#FAEAE8" },
        rule: "#DBDFE4",
      },
      fontFamily: {
        sans: ["'IBM Plex Sans'", "system-ui", "sans-serif"],
        mono: ["'IBM Plex Mono'", "ui-monospace", "monospace"],
      },
      fontSize: { "2xs": ["0.6875rem", { lineHeight: "1rem" }] },
      boxShadow: { panel: "0 1px 2px rgba(16,24,40,0.06), 0 8px 24px -16px rgba(16,24,40,0.28)" },
    },
  },
  plugins: [],
};
