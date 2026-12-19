"""Single-owner FIFO admission and turn leases; no model, network or Modal imports.

All methods run synchronously on the GPU gateway's one event loop. Never expose
this object from multiple processes/containers: it is not a distributed lock.
Engines must acknowledge clearing a released slot before it can be offered again.
"""

from collections import deque
from dataclasses import dataclass
import heapq
import secrets


@dataclass(frozen=True)
class QueuePolicy:
    slots: int = 2
    turn_seconds: int = 180
    offer_seconds: int = 20
    connecting_seconds: int = 30
    heartbeat_seconds: int = 15
    max_sessions: int = 256

    def __post_init__(self):
        if self.slots not in (1, 2):
            raise ValueError("This experiment supports one or two slots.")
        if min(self.turn_seconds, self.offer_seconds, self.connecting_seconds, self.heartbeat_seconds) <= 0:
            raise ValueError("Queue time limits must be positive.")


@dataclass
class Ticket:
    identity: str
    state: str = "waiting"
    last_seen: float = 0
    connected: bool = True
    slot: int | None = None
    epoch: str = ""
    offer_until: float = 0
    connect_until: float = 0
    deadline: float = 0
    reason: str = ""


@dataclass
class Slot:
    ready: bool = False
    identity: str | None = None
    epoch: str = ""
    clearing: str = ""


class SessionQueue:
    def __init__(self, starts_at: float, ends_at: float, policy: QueuePolicy | None = None):
        if ends_at <= starts_at:
            raise ValueError("Demo end must follow demo start.")
        self.policy = policy or QueuePolicy()
        self.starts_at, self.ends_at = starts_at, ends_at
        self.tickets: dict[str, Ticket] = {}
        self.waiting: deque[str] = deque()
        self.slots = [Slot() for _ in range(self.policy.slots)]
        self.actions: list[dict] = []
        self.ended = False

    def join(self, identity: str, now: float) -> Ticket:
        self.tick(now)
        if self.ended:
            raise ValueError("This demo has ended.")
        ticket = self.tickets.get(identity)
        if ticket is None:
            if len(self.tickets) >= self.policy.max_sessions:
                raise ValueError("The demo queue is full. Please try later.")
            ticket = Ticket(identity=identity, last_seen=now)
            self.tickets[identity] = ticket
            self.waiting.append(identity)
        elif ticket.state in ("paused", "left"):
            ticket.state, ticket.reason = "waiting", ""
            self.waiting.append(identity)
        ticket.last_seen, ticket.connected = now, True
        self.tick(now)
        return ticket

    def heartbeat(self, identity: str, now: float):
        ticket = self.tickets.get(identity)
        if ticket:
            ticket.last_seen, ticket.connected = now, True

    def disconnected(self, identity: str):
        ticket = self.tickets.get(identity)
        if ticket:
            ticket.connected = False

    def accept(self, identity: str, epoch: str, now: float):
        self.tick(now)
        ticket = self.tickets[identity]
        if ticket.state != "offered" or not secrets.compare_digest(ticket.epoch, epoch):
            raise ValueError("That offer expired. Please join the queue again.")
        ticket.state = "connecting"
        ticket.reason = ""
        ticket.connect_until = min(now + self.policy.connecting_seconds, self.ends_at)
        self.actions.append({"type": "begin", "slot": ticket.slot, "epoch": ticket.epoch})

    def first_output(self, identity: str, epoch: str, now: float) -> bool:
        self.tick(now)
        ticket = self.tickets.get(identity)
        if not ticket or ticket.epoch != epoch or ticket.state not in ("connecting", "live"):
            return False
        if ticket.state == "connecting":
            ticket.state = "live"
            ticket.reason = ""
            ticket.deadline = min(now + self.policy.turn_seconds, self.ends_at)
        return True

    def valid_stream(self, slot: int, epoch: str, now: float) -> Ticket | None:
        self.tick(now)  # renew an uncontested turn before checking its old deadline
        if self.ended or now >= self.ends_at or not 0 <= slot < len(self.slots):
            return None
        current = self.slots[slot]
        if not current.identity or not secrets.compare_digest(current.epoch, epoch):
            return None
        ticket = self.tickets[current.identity]
        limit = ticket.deadline if ticket.state == "live" else ticket.connect_until
        if ticket.state not in ("connecting", "live") or now >= limit:
            return None
        if now - ticket.last_seen >= self.policy.heartbeat_seconds:
            return None
        return ticket

    def leave(self, identity: str, now: float):
        ticket = self.tickets.get(identity)
        if not ticket:
            return
        self._release(ticket, "left", "You left the queue.")
        self.tick(now)

    def engine_ready(self, index: int, clear_epoch: str = ""):
        slot = self.slots[index]
        if slot.identity is not None or slot.clearing != clear_epoch:
            return  # stale reset acknowledgement must not free an occupied slot
        slot.ready, slot.clearing = True, ""

    def engine_failed(self, index: int):
        slot = self.slots[index]
        if slot.identity:
            self._release(self.tickets[slot.identity], "paused", "This slot stopped. Please rejoin.")
        slot.ready = False

    def finish(self):
        if self.ended:
            return
        self.ended = True
        for ticket in self.tickets.values():
            self._release(ticket, "ended", "This demo window has ended.")
        self.waiting.clear()

    def _release(self, ticket: Ticket, state: str, reason: str):
        if ticket.slot is not None:
            slot = self.slots[ticket.slot]
            old_epoch = slot.epoch
            slot.identity, slot.epoch, slot.ready = None, "", False
            slot.clearing = secrets.token_urlsafe(18)
            self.actions.append({"type": "clear", "slot": ticket.slot,
                                 "epoch": old_epoch, "clear_epoch": slot.clearing})
        self.waiting = deque(item for item in self.waiting if item != ticket.identity)
        ticket.state, ticket.reason = state, reason
        ticket.slot, ticket.epoch = None, ""
        ticket.offer_until = ticket.connect_until = ticket.deadline = 0
        if state == "waiting":
            self.waiting.append(ticket.identity)

    def tick(self, now: float):
        if self.ended:
            return
        if now >= self.ends_at:
            self.finish()
            return
        for ticket in list(self.tickets.values()):
            if ticket.state in ("waiting", "offered", "connecting", "live"):
                if now - ticket.last_seen >= self.policy.heartbeat_seconds:
                    self._release(ticket, "left", "Connection expired. Rejoin when you are ready.")
                elif ticket.state == "offered" and now >= ticket.offer_until:
                    self._release(ticket, "paused", "You missed your turn. Tap Rejoin queue when ready.")
                elif ticket.state == "connecting" and now >= ticket.connect_until:
                    self._release(ticket, "paused", "No AI picture arrived. Your slot was released; please retry.")

        # Decide all simultaneous expirations against the existing FIFO before
        # appending expired viewers, so one cannot immediately jump ahead.
        expired = [t for t in self.tickets.values() if t.state == "live" and now >= t.deadline]
        has_waiters = any(self.tickets[i].connected for i in self.waiting)
        for ticket in expired:
            if not has_waiters and ticket.connected:
                ticket.deadline = min(now + self.policy.turn_seconds, self.ends_at)
            else:
                self._release(ticket, "waiting", "Your turn ended. Your garment is kept for your next turn.")

        if now < self.starts_at:
            return
        for index, slot in enumerate(self.slots):
            if not slot.ready or slot.identity is not None:
                continue
            identity = next((i for i in self.waiting if self.tickets[i].connected), None)
            if identity is None:
                break
            self.waiting.remove(identity)
            ticket = self.tickets[identity]
            slot.identity, slot.epoch = identity, secrets.token_urlsafe(32)
            ticket.state, ticket.slot, ticket.epoch = "offered", index, slot.epoch
            ticket.offer_until = min(now + self.policy.offer_seconds, self.ends_at)
            ticket.reason = "Your turn. Start your camera to accept."

        # Bound retention of abandoned browser identities over a long window.
        for identity, ticket in list(self.tickets.items()):
            if ticket.state in ("paused", "left") and now - ticket.last_seen > 300:
                del self.tickets[identity]

    def take_actions(self) -> list[dict]:
        actions, self.actions = self.actions, []
        return actions

    def snapshot(self, identity: str, now: float) -> dict:
        ticket = self.tickets[identity]
        order = [i for i in self.waiting if self.tickets[i].connected]
        position = order.index(identity) + 1 if identity in order else None
        eta = None
        if position:
            availability = []
            for slot in self.slots:
                active = self.tickets.get(slot.identity or "")
                if active:
                    if active.state == "live":
                        limit = active.deadline
                    elif active.state == "connecting":
                        limit = active.connect_until + self.policy.turn_seconds
                    else:
                        limit = active.offer_until + self.policy.connecting_seconds + self.policy.turn_seconds
                    limit = min(limit, self.ends_at)
                    heapq.heappush(availability, max(now, self.starts_at, limit))
                elif slot.ready:
                    heapq.heappush(availability, max(now, self.starts_at))
            # Warming/clearing times are unknown; omit an ETA if no slot is ready.
            for _ in range(position):
                if not availability:
                    break
                at = heapq.heappop(availability)
                eta = max(0, round(at - now))
                heapq.heappush(availability, at + self.policy.turn_seconds)
        return {"state": ticket.state, "slot": ticket.slot, "lease": ticket.epoch,
                "position": position, "waiting": len(order), "waitSeconds": eta,
                "offerUntil": ticket.offer_until, "deadline": ticket.deadline,
                "serverNow": now, "startsAt": self.starts_at, "endsAt": self.ends_at,
                "turnSeconds": self.policy.turn_seconds, "message": ticket.reason,
                "readySlots": sum(s.ready for s in self.slots), "slots": self.policy.slots}
