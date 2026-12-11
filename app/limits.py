"""In-memory limits: questions per day, and requests per minute. A restart resets them."""
import datetime
import time
from collections import Counter, defaultdict, deque


class DailyLimiter:
    """Questions per client and in total per day, so a spike can't drain the OpenAI balance."""

    def __init__(self, limit: int, global_limit: int):
        self.limit = limit
        self.global_limit = global_limit
        self.day = None
        self.counts: Counter = Counter()

    def allow(self, client: str, n: int) -> bool:
        today = datetime.date.today()
        if today != self.day:
            self.day, self.counts = today, Counter()
        if self.counts[client] + n > self.limit or self.counts.total() + n > self.global_limit:
            return False
        self.counts[client] += n
        return True


class RateLimiter:
    """At most `per_minute` requests per client in any 60 s window."""

    def __init__(self, per_minute: int, clock=time.monotonic):
        self.per_minute = per_minute
        self.clock = clock
        self.hits: dict[str, deque] = defaultdict(deque)

    def retry_after(self, client: str) -> int:
        """0 = allowed (and counted); otherwise seconds until the next request is allowed."""
        now = self.clock()
        hits = self.hits[client]
        while hits and now - hits[0] >= 60:
            hits.popleft()
        if len(hits) >= self.per_minute:
            return max(1, int(60 - (now - hits[0])) + 1)
        hits.append(now)
        return 0
