"""Compare registered Hy4 shift indexing against the previous divide binary."""
from wavecol_header_production_ab import main
from wavecol_row_shift_ab import ARMS, ENGINE

PARENT = '227d45f482137a57ec6b4f2d648cdd2e20deeb87'


if __name__ == '__main__':
    main(engine=ENGINE, arms=ARMS, parent_revision=PARENT)
