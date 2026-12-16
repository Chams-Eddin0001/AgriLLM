const CSRF_KEY = "agrillm_csrf";

export function getCsrfToken(): string {
  if (typeof window === "undefined") return "";
  return sessionStorage.getItem(CSRF_KEY) || localStorage.getItem(CSRF_KEY) || "";
}

export function setCsrfToken(token: string): void {
  if (typeof window === "undefined") return;
  if (token) {
    sessionStorage.setItem(CSRF_KEY, token);
    localStorage.setItem(CSRF_KEY, token);
  } else {
    sessionStorage.removeItem(CSRF_KEY);
    localStorage.removeItem(CSRF_KEY);
  }
}

export async function apiFetch(input: string, init: RequestInit = {}): Promise<Response> {
  const headers = new Headers(init.headers || {});
  const method = (init.method || "GET").toUpperCase();
  if (["POST", "PUT", "PATCH", "DELETE"].includes(method)) {
    const csrf = getCsrfToken();
    if (csrf) headers.set("x-csrf-token", csrf);
  }
  return fetch(input, { ...init, headers, credentials: "include" });
}
