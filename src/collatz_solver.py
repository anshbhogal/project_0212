def collatz(n):
    """
    Implements the Collatz function:
    n/2 if n is even
    3n+1 if n is odd
    """
    if n % 2 == 0:
        return n // 2
    else:
        return 3 * n + 1

def generate_sequence(n):
    """
    Generates the full Collatz sequence for a given starting number n.
    """
    sequence = [n]
    while n != 1:
        n = collatz(n)
        sequence.append(n)
    return sequence
