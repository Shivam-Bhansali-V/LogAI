import type { Metadata } from "next";
import { IBM_Plex_Sans, JetBrains_Mono } from "next/font/google";
import "./globals.css";

const plex = IBM_Plex_Sans({
  subsets: ["latin"],
  weight: ["400", "500", "600", "700"],
  variable: "--font-plex",
});

const mono = JetBrains_Mono({
  subsets: ["latin"],
  weight: ["400", "500", "600", "700"],
  variable: "--font-mono",
});

export const metadata: Metadata = {
  title: "LogPulse | Predictive Incident Intelligence Console",
  description: "Multi-Agent LangGraph & Groq Telemetry, Anomaly Detection, RCA & Failure Forecasting",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en" className={`${plex.variable} ${mono.variable}`}>
      <body className="min-h-screen bg-[#F4F5F7] text-[#0F172A] selection:bg-[#0F172A] selection:text-[#FFFFFF]">
        {children}
      </body>
    </html>
  );
}
