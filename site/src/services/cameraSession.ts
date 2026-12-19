/** Control connection to the CPU portal. No request is made until Start camera. */
export const cameraSessionsEnabled = document.documentElement.dataset.cameraSessions === "1";
// Capture before share.ts removes private URL values, including in browsers
// where localStorage is unavailable.
const accessFromLink = new URLSearchParams(location.hash.replace(/^#/, "")).get("t")
  ?? new URLSearchParams(location.search).get("t");

/** The private portal token is separate from each short-lived GPU token. */
export function cameraAccessToken(): string {
  if (accessFromLink) return accessFromLink;
  try {
    return (JSON.parse(localStorage.getItem("fynd-studio-share") ?? "{}") as { token?: string }).token ?? "";
  } catch {
    return "";
  }
}

type Connection = { url: string; token: string };
type SessionMessage = {
  state: "starting" | "warming" | "ready" | "stopped" | "error";
  sid?: string;
  stopKey?: string;
  url?: string;
  token?: string;
  message?: string;
};

export class CameraSession {
  private socket: WebSocket | null = null;
  private heartbeat = 0;
  private stopping = false;
  private sid = "";
  private stopKey = "";
  private rejectStart: ((error: Error) => void) | null = null;

  start(onStatus: (message: string) => void, onEnded: (message: string) => void): Promise<Connection> {
    const url = new URL("/session", location.origin);
    url.protocol = url.protocol === "https:" ? "wss:" : "ws:";
    const socket = new WebSocket(url);
    this.socket = socket;
    let ready = false;
    let ended = false;
    return new Promise<Connection>((resolve, reject) => {
      this.rejectStart = reject;
      const fail = (message: string) => {
        if (ended) return;
        ended = true;
        reject(new Error(message));
        if (ready && !this.stopping) onEnded(message);
        this.stop();
      };
      socket.onopen = () => {
        if (this.stopping) {
          socket.close();
          return;
        }
        socket.send(JSON.stringify({ type: "start", token: cameraAccessToken() }));
        onStatus("Requesting your GPU. You can cancel below.");
        this.heartbeat = window.setInterval(() => {
          if (socket.readyState === WebSocket.OPEN && !this.stopping) socket.send(JSON.stringify({ type: "heartbeat" }));
        }, 5_000);
      };
      socket.onmessage = (event: MessageEvent<string>) => {
        let message: SessionMessage;
        try {
          message = JSON.parse(event.data) as SessionMessage;
        } catch {
          fail("The session service returned an unreadable answer.");
          return;
        }
        if (message.sid && message.stopKey) {
          this.sid = message.sid;
          this.stopKey = message.stopKey;
        }
        if (this.stopping) {
          if (message.state === "stopped") socket.close();
          return;
        }
        if (message.state === "starting") {
          onStatus("Waiting for a GPU. A cold start can take several minutes. You can cancel below.");
        } else if (message.state === "warming") {
          onStatus("Your GPU is starting the AI model. Please keep this page open. You can cancel below.");
        } else if (message.state === "ready" && message.url && message.token) {
          ready = true;
          this.rejectStart = null;
          resolve({ url: message.url, token: message.token });
        } else if (message.state === "error") {
          fail(message.message ?? "The GPU could not start. Please try again later.");
        } else if (message.state === "stopped") {
          fail("The GPU session has stopped. Press Start camera when you want to try again.");
        }
      };
      socket.onerror = () => fail("Could not reach the session service. Check your connection and try again.");
      socket.onclose = (event) => {
        clearInterval(this.heartbeat);
        if (this.stopping) return;
        // Explicit server codes get their own text so an auth or server-busy
        // failure is not read as a network drop.
        if (event.code === 4401) fail("Wrong or missing access token.");
        else if (event.code === 4409) fail("The GPU is serving another person right now. Try again in a minute.");
        else if (event.code === 4410) fail("Another tab or device took over this GPU session. Close the other one, then press Start camera.");
        else fail("The connection to the GPU session service dropped. Press Start camera to try again.");
      };
    });
  }

  stop(): void {
    if (this.stopping) return;
    this.stopping = true;
    clearInterval(this.heartbeat);
    this.rejectStart?.(new DOMException("Camera stopped.", "AbortError"));
    this.rejectStart = null;
    const socket = this.socket;
    if (socket?.readyState === WebSocket.OPEN) {
      socket.send(JSON.stringify({ type: "stop" }));
      // Wait briefly for cancellation acknowledgement before closing control.
      window.setTimeout(() => socket.close(), 6_000);
    } else {
      socket?.close();
    }
    if (this.sid && this.stopKey) {
      const body = JSON.stringify({ sid: this.sid, key: this.stopKey });
      // Works during pagehide too. The server heartbeat is the final fallback.
      let sent = false;
      try {
        sent = navigator.sendBeacon?.("/session/stop", new Blob([body], { type: "text/plain" })) ?? false;
      } catch {
        /* Fall back when the browser's beacon queue is full. */
      }
      if (!sent) {
        void fetch("/session/stop", { method: "POST", body, keepalive: true }).catch(() => {});
      }
    }
  }
}
