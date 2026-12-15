"""Compare registered Hy4 dense Q8_0 dispatch against its generic fallback."""
from dense_q8_checked_ab import main


if __name__ == '__main__':
    main(registered=True)
