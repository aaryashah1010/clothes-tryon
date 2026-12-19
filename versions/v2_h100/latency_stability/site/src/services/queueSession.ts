/** Scheduled-demo control. Joining/refreshing never asks Modal to allocate a GPU. */
import { cameraAccessToken } from "./cameraSession";

export const queuedSessionsEnabled = document.documentElement.dataset.queueSessions === "1";

export type QueueState = "closed" | "starting" | "warming" | "waiting" | "offered" | "connecting" | "live"
  | "paused" | "left" | "ended" | "failed" | "duplicate" | "reconnecting";
export type QueueStatus = {
  state: QueueState;
  message?: string;
  position?: number | null;
  waitSeconds?: number | null;
  offerUntil?: number;
  deadline?: number;
  startsAt?: number;
  endsAt?: number;
  serverNow?: number;
  readySlots?: number;
  slots?: number;
  lease?: string;
  path?: string;
};
type Connection = { url: string; token: string };
type PortalStatus = QueueStatus & { url?: string; windowId?: string };
const ID_KEY = "fynd-queue-identity";
const RESUME_KEY = "fynd-queue-resume";

function randomId(): string {
  return Array.from(crypto.getRandomValues(new Uint8Array(24)), (b) => b.toString(16).padStart(2, "0")).join("");
}

function identity(): string {
  try {
    let value = localStorage.getItem(ID_KEY);
    if (!value || !/^[A-Za-z0-9_-]{24,96}$/.test(value)) {
      value = randomId();
      localStorage.setItem(ID_KEY, value);
    }
    return value;
  } catch {
    return randomId();
  }
}

export function shouldResumeQueue(): boolean {
  try { return localStorage.getItem(RESUME_KEY) === "1"; } catch { return false; }
}

export class QueueSession {
  status: QueueStatus = { state: "starting" };
  private readonly identity = identity();
  private readonly client = randomId();
  private socket: WebSocket | null = null;
  private stopped = false;
  private heartbeat = 0;
  private reconnectTimer = 0;
  private portalTimer = 0;
  private connectTimer = 0;
  private attempt = 0;
  private gpuOrigin = "";
  private receivedAt = performance.now();
  private serverAt = Date.now() / 1000;
  private disconnectedAt = 0;
  private acceptPending: { resolve: (value: Connection) => void; reject: (error: Error) => void } | null = null;

  constructor(private readonly onStatus: (status: QueueStatus) => void) {}

  join(): void {
    this.stopped = false;
    try { localStorage.setItem(RESUME_KEY, "1"); } catch { /* private mode */ }
    void this.findWindow(++this.attempt);
  }

  rejoin(): void {
    if (this.socket?.readyState === WebSocket.OPEN) {
      this.socket.send(JSON.stringify({ type: "join" }));
    } else {
      this.join();
    }
  }

  now(): number {
    return this.serverAt + (performance.now() - this.receivedAt) / 1000;
  }

  private publish(status: QueueStatus): void {
    this.status = status;
    this.receivedAt = performance.now();
    this.serverAt = status.serverNow ?? Date.now() / 1000;
    if ((status.state === "connecting" || status.state === "live") && status.path && status.lease) {
      this.acceptPending?.resolve({ url: new URL(status.path, this.gpuOrigin).href, token: status.lease });
      this.acceptPending = null;
    } else if (["waiting", "paused", "left", "ended", "failed", "duplicate"].includes(status.state)) {
      this.acceptPending?.reject(new Error(status.message ?? "Your slot is no longer available."));
      this.acceptPending = null;
    }
    this.onStatus(status);
  }

  private async findWindow(attempt: number): Promise<void> {
    if (this.stopped || attempt !== this.attempt) return;
    try {
      const response = await fetch("/demo/status", { headers: { "X-Token": cameraAccessToken() }, cache: "no-store",
                                                     signal: AbortSignal.timeout(10_000) });
      const status = await response.json() as PortalStatus;
      if (this.stopped || attempt !== this.attempt) return;
      if (!response.ok) throw new Error(status.message ?? "Could not reach the demo service.");
      if (status.state === "ended" || status.state === "failed") {
        this.publish(status);
        this.detach(false);
        return;
      }
      if (!status.url) {
        this.publish(status);
        this.portalTimer = window.setTimeout(() => void this.findWindow(attempt), 3_000);
        return;
      }
      this.gpuOrigin = new URL(status.url).origin;
      this.connect();
    } catch (error) {
      if (this.stopped || attempt !== this.attempt) return;
      this.publish({ state: "failed", message: error instanceof Error ? error.message : "Could not reach the demo service." });
      this.detach(false);
    }
  }

  private connect(): void {
    if (this.stopped) return;
    const address = new URL("/queue", this.gpuOrigin);
    address.protocol = address.protocol === "https:" ? "wss:" : "ws:";
    const socket = new WebSocket(address);
    this.socket = socket;
    clearTimeout(this.connectTimer);
    this.connectTimer = window.setTimeout(() => {
      if (this.socket === socket && socket.readyState === WebSocket.CONNECTING) socket.close();
    }, 10_000);
    socket.onopen = () => {
      clearTimeout(this.connectTimer);
      if (this.stopped || this.socket !== socket) { socket.close(); return; }
      socket.send(JSON.stringify({ type: "join", token: cameraAccessToken(), identity: this.identity, client: this.client }));
      clearInterval(this.heartbeat);
      this.heartbeat = window.setInterval(() => {
        if (socket.readyState === WebSocket.OPEN) socket.send(JSON.stringify({ type: "heartbeat" }));
      }, 5_000);
    };
    socket.onmessage = (event: MessageEvent<string>) => {
      if (this.stopped || this.socket !== socket) return;
      try {
        const status = JSON.parse(event.data) as QueueStatus;
        this.disconnectedAt = 0;
        this.publish(status);
        if (["ended", "failed", "duplicate"].includes(status.state)) this.detach(false);
      } catch {
        this.publish({ state: "failed", message: "The demo sent an unreadable status. Please rejoin." });
        this.detach(false);
      }
    };
    socket.onclose = (event) => {
      if (this.stopped || this.socket !== socket) return;
      clearTimeout(this.connectTimer);
      clearInterval(this.heartbeat);
      // Explicit server codes override the generic reconnect grace. They
      // signal a deliberate decision by the gateway that no retry can undo.
      if (event.code === 4401) {
        this.publish({ state: "failed", message: "This demo needs its private access link." });
        this.detach(false);
        return;
      }
      if (event.code === 4409) {
        this.publish({ state: "duplicate", message: "Your session is open in another tab. Use that tab or close it first." });
        this.detach(false);
        return;
      }
      if (event.code === 4410) {
        this.publish({ state: "duplicate", message: "Another tab or device took over this session. Open only one at a time." });
        this.detach(false);
        return;
      }
      if (event.code === 4411) {
        // Lease or demo window ended; the server already set a final state.
        this.publish({ state: "ended", message: "This demo window has ended." });
        this.detach(false);
        return;
      }
      if (!this.disconnectedAt) this.disconnectedAt = performance.now();
      if (performance.now() - this.disconnectedAt > 15_000) {
        this.publish({ state: "failed", message: "The connection could not recover. Rejoin when you are online; your garment is kept." });
        this.detach(false);
        return;
      }
      this.publish({ state: "reconnecting", message: "Reconnecting to the demo. Your original turn limit still applies." });
      this.reconnectTimer = window.setTimeout(() => this.connect(), 1_000);
    };
    socket.onerror = () => socket.close();
  }

  accept(): Promise<Connection> {
    if (this.socket?.readyState !== WebSocket.OPEN) return Promise.reject(new Error("Reconnect to the queue first."));
    const status = this.status;
    if ((status.state === "live" || status.state === "connecting") && status.path && status.lease) {
      return Promise.resolve({ url: new URL(status.path, this.gpuOrigin).href, token: status.lease });
    }
    if (status.state !== "offered" || !status.lease) return Promise.reject(new Error("Wait for your turn before starting the camera."));
    this.acceptPending?.reject(new Error("A camera request is already in progress."));
    return new Promise((resolve, reject) => {
      this.acceptPending = { resolve, reject };
      this.socket!.send(JSON.stringify({ type: "accept", lease: status.lease }));
    });
  }

  leave(): void {
    if (this.socket?.readyState === WebSocket.OPEN) this.socket.send(JSON.stringify({ type: "leave" }));
    this.detach(false);
  }

  /** On reload, preserve the ticket and let the server's short reconnect grace apply. */
  detach(preserveTicket = true): void {
    this.stopped = true;
    this.attempt++;
    clearInterval(this.heartbeat);
    clearTimeout(this.reconnectTimer);
    clearTimeout(this.portalTimer);
    clearTimeout(this.connectTimer);
    this.acceptPending?.reject(new DOMException("Camera stopped.", "AbortError"));
    this.acceptPending = null;
    this.socket?.close();
    this.socket = null;
    if (!preserveTicket) {
      try { localStorage.removeItem(RESUME_KEY); } catch { /* private mode */ }
    }
  }
}
