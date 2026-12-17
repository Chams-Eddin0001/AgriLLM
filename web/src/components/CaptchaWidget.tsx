"use client";

import React, { useEffect, useRef } from "react";

interface CaptchaWidgetProps {
  onToken: (token: string) => void;
}

export function CaptchaWidget({ onToken }: CaptchaWidgetProps) {
  const siteKey = process.env.NEXT_PUBLIC_TURNSTILE_SITE_KEY || "";
  const containerRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    if (!siteKey || !containerRef.current) return;
    const win = window as unknown as {
      turnstile?: {
        render: (el: HTMLElement, opts: { sitekey: string; callback: (t: string) => void }) => string;
        remove?: (id: string) => void;
      };
    };
    const renderWidget = () => {
      if (win.turnstile && containerRef.current) {
        containerRef.current.innerHTML = "";
        win.turnstile.render(containerRef.current, {
          sitekey: siteKey,
          callback: (token: string) => onToken(token),
        });
      }
    };

    if (win.turnstile) {
      renderWidget();
      return;
    }

    const script = document.createElement("script");
    script.src = "https://challenges.cloudflare.com/turnstile/v0/api.js?render=explicit";
    script.async = true;
    script.defer = true;
    script.onload = renderWidget;
    document.head.appendChild(script);
  }, [siteKey, onToken]);

  if (!siteKey) return null;

  return <div ref={containerRef} className="my-2 flex justify-center" aria-label="CAPTCHA verification" />;
}
