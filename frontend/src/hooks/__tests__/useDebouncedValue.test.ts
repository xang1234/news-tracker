import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import { renderHook, act } from '@testing-library/react';
import { useDebouncedValue } from '../useDebouncedValue';

describe('useDebouncedValue', () => {
  beforeEach(() => {
    vi.useFakeTimers();
  });

  afterEach(() => {
    vi.useRealTimers();
  });

  it('returns the initial value immediately and delays subsequent updates', () => {
    const { result, rerender } = renderHook(
      ({ value, delay }) => useDebouncedValue(value, delay),
      { initialProps: { value: 'a', delay: 250 } },
    );

    expect(result.current).toBe('a');

    // Simulate rapid typing: 5 keystrokes within 200ms
    for (const next of ['ab', 'abc', 'abcd', 'abcde', 'abcdef']) {
      rerender({ value: next, delay: 250 });
      act(() => {
        vi.advanceTimersByTime(40);
      });
    }

    // Still debounced at initial value
    expect(result.current).toBe('a');

    // Advance past debounce delay from last keystroke
    act(() => {
      vi.advanceTimersByTime(250);
    });

    expect(result.current).toBe('abcdef');
  });

  it('passes through immediately when delayMs <= 0', () => {
    const { result, rerender } = renderHook(
      ({ value, delay }) => useDebouncedValue(value, delay),
      { initialProps: { value: 'x', delay: 0 } },
    );

    rerender({ value: 'xy', delay: 0 });
    expect(result.current).toBe('xy');
  });
});
