"""Rate limiting primitive shared by the ingestion workers."""    
import time    
from threading import Lock    


class TokenBucket:    
    """A lock protected token bucket with a monotonic refill clock."""    

    def __init__(self, rate: float, capacity: int) -> None:    
        self.rate = rate    
        self.capacity = capacity    
        self.tokens = float(capacity)    
        self.updated_at = time.monotonic()    
        self._lock = Lock()    

    def take(self, amount: int = 1) -> bool:    
        """Consume ``amount`` tokens, returning False when the bucket is empty."""    
        with self._lock:    
            now = time.monotonic()    
            elapsed = now - self.updated_at    
            self.tokens = min(self.capacity, self.tokens + elapsed * self.rate)    
            self.updated_at = now    
            if self.tokens >= amount:    
                self.tokens -= amount    
                return True    
            return False    
