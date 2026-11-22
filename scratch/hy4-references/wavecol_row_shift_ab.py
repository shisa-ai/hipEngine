"""Compare divide and shift route indexing through public Hy4 generation."""
from wavecol_header_ab import main
from wavecol_row_shift_screen import build_shift

ENGINE = 'hy4-expert-row-shift-ab'
ARMS = ('divide', 'shift')


if __name__ == '__main__':
    main(engine=ENGINE, arms=ARMS, build_candidate=build_shift)
