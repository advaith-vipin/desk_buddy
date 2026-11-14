"""Logging utilities for Desk Buddy."""
import sys
import logging
from typing import Optional
from desk_buddy.utils.config import config


class StateLogger:
    """Logger that shows current state in terminal."""
    
    STATES = ['LISTENING', 'TRANSCRIBING', 'THINKING', 'SPEAKING', 'IDLE', 'ERROR']
    COLORS = {
        'LISTENING': '\033[92m',      # Green
        'TRANSCRIBING': '\033[93m',   # Yellow
        'THINKING': '\033[94m',       # Blue
        'SPEAKING': '\033[95m',       # Magenta
        'IDLE': '\033[90m',           # Gray
        'ERROR': '\033[91m',          # Red
        'RESET': '\033[0m',
    }
    
    def __init__(self):
        self._current_state = 'IDLE'
        self._show_state = config.get('logging', 'show_state', True)
        self._logger = logging.getLogger('desk_buddy')
    
    def set_state(self, state: str) -> None:
        """Set and display the current state."""
        if state not in self.STATES:
            state = 'IDLE'
        self._current_state = state
        if self._show_state:
            color = self.COLORS.get(state, '')
            reset = self.COLORS['RESET']
            sys.stdout.write(f'\r{color}[{state:14s}]{reset} ')
            sys.stdout.flush()
    
    def get_state(self) -> str:
        """Get current state."""
        return self._current_state
    
    def log(self, level: int, message: str) -> None:
        """Log a message with the current state context."""
        if self._show_state and self._current_state != 'IDLE':
            # Clear the state line first
            sys.stdout.write('\r' + ' ' * 20 + '\r')
            sys.stdout.flush()
        self._logger.log(level, message)
        if self._show_state and self._current_state != 'IDLE':
            # Restore state display
            self.set_state(self._current_state)
    
    def info(self, message: str) -> None:
        self.log(logging.INFO, message)
    
    def warning(self, message: str) -> None:
        self.log(logging.WARNING, message)
    
    def error(self, message: str) -> None:
        self.log(logging.ERROR, message)
    
    def debug(self, message: str) -> None:
        self.log(logging.DEBUG, message)


def setup_logging(level: str = "INFO") -> logging.Logger:
    """Set up application logging."""
    logger = logging.getLogger('desk_buddy')
    logger.setLevel(getattr(logging, level.upper(), logging.INFO))
    
    # Remove existing handlers
    for handler in logger.handlers[:]:
        logger.removeHandler(handler)
    
    # Console handler with simple format
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))
    logger.addHandler(handler)
    
    return logger


# Global state logger instance
state_logger = StateLogger()
logger = setup_logging(config.get('logging', 'level', 'INFO'))