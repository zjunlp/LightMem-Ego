class HarnessError(Exception):
    """A client-safe error. Never forward upstream bodies or credential-bearing URLs."""

    def __init__(self, message: str, status_code: int = 502):
        super().__init__(message)
        self.status_code = status_code
